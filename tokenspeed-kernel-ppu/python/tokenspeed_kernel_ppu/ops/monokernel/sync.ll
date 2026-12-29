; Copyright (c) 2026 LightSeek Foundation
;
; Permission is hereby granted, free of charge, to any person obtaining a copy
; of this software and associated documentation files (the "Software"), to deal
; in the Software without restriction, including without limitation the rights
; to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
; copies of the Software, and to permit persons to whom the Software is
; furnished to do so, subject to the following conditions:
;
; The above copyright notice and this permission notice shall be included in
; all copies or substantial portions of the Software.
;
; THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
; IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
; FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
; AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
; LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
; OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
; SOFTWARE.

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

define i32 @__tokenspeed_ppu_grid_sync(i64 %addr, i32 %step) alwaysinline convergent nounwind {
entry:
  %bar = inttoptr i64 %addr to ptr addrspace(1)
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %leader = icmp eq i32 %tid, 0
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br i1 %leader, label %arrive, label %exit
arrive:
  %prior = call i32 asm sideeffect "ppu.atom.global.gpu.release.add.u32 $0, [ $1 + 0 ], $2;", "=r,l,r,~{memory}"(ptr addrspace(1) %bar, i32 %step)
  br label %poll
poll:
  %value = load atomic volatile i32, ptr addrspace(1) %bar syncscope("device") monotonic, align 4
  %bits = xor i32 %value, %prior
  %done = icmp slt i32 %bits, 0
  br i1 %done, label %acquire, label %poll
acquire:
  fence syncscope("device") acquire
  br label %exit
exit:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  ret i32 0
}

define i64 @__tokenspeed_ppu_wait_tag(i64 %addr, i64 %initial, i32 %tag) alwaysinline nounwind {
entry:
  %bar = inttoptr i64 %addr to ptr addrspace(1)
  br label %check
check:
  %value = phi i64 [ %initial, %entry ], [ %next, %poll ]
  %epoch = lshr i64 %value, 32
  %key = trunc i64 %epoch to i32
  %done = icmp eq i32 %key, %tag
  br i1 %done, label %exit, label %poll
poll:
  %next = load atomic volatile i64, ptr addrspace(1) %bar monotonic, align 8
  br label %check
exit:
  ret i64 %value
}
