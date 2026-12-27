cat /proc/driver/alixpu/version; cat /usr/local/PPU_SDK/release.yaml | head -5
ls -lh "$W/compat/lib"; cp "$W/compat/lib/"*.so "$R/evidence/"
file "$W/compat/lib/"*.so
readelf -S "$W/compat/lib/"*.so | grep -Ei 'fat|ppu|bin|offload' || :
grep -oE -- '-gencode=[^ ]+|--offload-arch=[^ ]+|_GLIBCXX_USE_CXX11_ABI=.' "$W/build_compatibility.log" | sort -u
ls -l /usr/local/PPU_SDK/targets
grep -nE 'HIDDEN_DIM:|NUM_HEADS:|NUM_FEATURE_LEVELS:|NUM_ENC_POINTS:|NUM_DEC_POINTS:|USE_DAB:' FusionTrack_code/configs/train*yaml
ls -lh "$W/"*.log; tail -4 "$W/numerical_comparison.log" | cut -c1-240
grep -n 'error:' "$W/build_original.log" | cut -c1-240 | head -4
