grep -F 'error: no viable conversion' "$R/build_original.log" | cut -c1-320
u="$O/src/cuda/ms_deform_attn_cuda.cu"
sed -i 's/AT_DISPATCH_FLOATING_TYPES(value.type(),/AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),/' "$u"
git diff -- "$u"
git add "$u"
git -c user.name="FusionTrack Reproduction" -c user.email="reproduction@localhost" commit -m '03: pass ScalarType to both AT_DISPATCH_FLOATING_TYPES sites for torch 2.6 (original build errors at 64,134)'
git diff --binary HEAD^ HEAD > "$R/patches/02_compatibility.patch"
cd "$O"
export B="$W/compat"
mkdir "$B"
PYTHONPATH="$T" python -u -c 'import guard,runpy;runpy.run_path("setup.py",run_name="__main__")' build_ext --build-temp "$B/obj" --build-lib "$B/lib"
sha256sum "$B/lib/"*.so
