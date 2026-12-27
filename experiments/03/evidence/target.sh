objcopy --dump-section .hggc_fatbin="$W/target.bin" "$W"/compat/lib/*.so "$W/probe.so"
strings "$W/target.bin" | grep -Ei 'ppu|hggc|gfx[0-9]|sm_[0-9]|zw8|hgpu|alixpu|target-cpu' | cut -c1-130 | head -30 || :
grep -nE 'reference_points|MSDeformAttn|self_attn\(' FusionTrack_code/models/deformable_encoder.py
grep -nE 'forward|backward|gradcheck' "$M/models/ops/test.py" 
cat "$W/commands.tsv" | cut -f1,5; tail -4 "$W/numerical_retry.log" | cut -c1-170
