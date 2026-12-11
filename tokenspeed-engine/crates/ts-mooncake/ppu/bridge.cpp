// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace py = pybind11;

namespace {

// The rank host embeds CPython. Its RDMA worker threads enter the vendor
// binding with the GIL; the binding owns the engine and the transport.
template <typename T, typename F>
T call_vendor(T failure, F call) noexcept {
    py::gil_scoped_acquire gil;
    try {
        return call();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Mooncake: %s\n", error.what());
        return failure;
    }
}

int transfer(py::handle engine, const char* target, bool read, const py::list& sources,
             const py::list& destinations, const py::list& lengths) {
    // The vendor takes local buffers first for both operations. The host
    // passes source buffers first, including for a READ from the peer.
    auto method = read ? "batch_transfer_sync_read" : "batch_transfer_sync_write";
    return engine
        .attr(method)(target, read ? destinations : sources, read ? sources : destinations, lengths)
        .cast<int>();
}

int spans(PyObject* engine, const char* target, bool read, const uint64_t* src, const uint64_t* dst,
          const uint64_t* sizes, size_t count) {
    return call_vendor(-1, [&] {
        if (!count) return 0;
        py::list sources, destinations, lengths;
        for (size_t i = 0; i < count; ++i) {
            sources.append(src[i]);
            destinations.append(dst[i]);
            lengths.append(sizes[i]);
        }
        return transfer(engine, target, read, sources, destinations, lengths);
    });
}

int pages(PyObject* engine, const char* target, bool read, const int64_t* src, const int64_t* dst,
          size_t n_pages, const int64_t* fields, size_t n_fields, size_t batch_limit) {
    return call_vendor(-1, [&] {
        py::list sources, destinations, lengths;
        for (size_t f = 0; f < n_fields; ++f) {
            const auto* field = fields + 5 * f;
            for (size_t i = 0; i < n_pages; ++i) {
                sources.append(uint64_t(field[0]) + uint64_t(src[i]) * field[1]);
                destinations.append(uint64_t(field[2]) + uint64_t(dst[i]) * field[3]);
                lengths.append(field[4]);
                if (batch_limit && sources.size() == batch_limit) {
                    int status = transfer(engine, target, read, sources, destinations, lengths);
                    if (status) return status;
                    sources = py::list();
                    destinations = py::list();
                    lengths = py::list();
                }
            }
        }
        return sources.empty() ? 0 : transfer(engine, target, read, sources, destinations, lengths);
    });
}

}  // namespace

// The host loads the following C entry points directly from this extension.
PYBIND11_MODULE(_ppu_mooncake, m) {}

extern "C" {

PYBIND11_EXPORT int ts_mooncake_abi_version() { return 1; }

PYBIND11_EXPORT PyObject* ts_mooncake_create(const char* host, const char* metadata,
                                             const char* protocol, const char* devices) {
    return call_vendor<PyObject*>(nullptr, [&]() -> PyObject* {
        auto engine = py::module_::import("mooncake.engine").attr("TransferEngine")();
        if (engine.attr("initialize")(host, metadata, protocol, devices).cast<int>() != 0)
            return nullptr;
        return engine.release().ptr();
    });
}

PYBIND11_EXPORT void ts_mooncake_destroy(PyObject* engine) {
    py::gil_scoped_acquire gil;
    Py_DECREF(engine);
}

PYBIND11_EXPORT int ts_mooncake_rpc_port(PyObject* engine) {
    return call_vendor(-1, [&] { return py::handle(engine).attr("get_rpc_port")().cast<int>(); });
}

PYBIND11_EXPORT int ts_mooncake_register(PyObject* engine, void* address, size_t length) {
    return call_vendor(-1, [&] {
        return py::handle(engine)
            .attr("register_memory")(reinterpret_cast<uintptr_t>(address), length)
            .cast<int>();
    });
}

PYBIND11_EXPORT int ts_mooncake_unregister(PyObject* engine, void* address) {
    return call_vendor(-1, [&] {
        return py::handle(engine)
            .attr("unregister_memory")(reinterpret_cast<uintptr_t>(address))
            .cast<int>();
    });
}

PYBIND11_EXPORT int ts_mooncake_write(PyObject* engine, const char* target, const uint64_t* src,
                                      const uint64_t* dst, const uint64_t* sizes, size_t count) {
    return spans(engine, target, false, src, dst, sizes, count);
}

PYBIND11_EXPORT int ts_mooncake_read(PyObject* engine, const char* target, const uint64_t* src,
                                     const uint64_t* dst, const uint64_t* sizes, size_t count) {
    return spans(engine, target, true, src, dst, sizes, count);
}

PYBIND11_EXPORT int ts_mooncake_write_pages(PyObject* engine, const char* target,
                                            const int64_t* src, const int64_t* dst, size_t n_pages,
                                            const int64_t* fields, size_t n_fields,
                                            size_t batch_limit) {
    return pages(engine, target, false, src, dst, n_pages, fields, n_fields, batch_limit);
}

PYBIND11_EXPORT int ts_mooncake_read_pages(PyObject* engine, const char* target, const int64_t* src,
                                           const int64_t* dst, size_t n_pages,
                                           const int64_t* fields, size_t n_fields,
                                           size_t batch_limit) {
    return pages(engine, target, true, src, dst, n_pages, fields, n_fields, batch_limit);
}

}  // extern "C"
