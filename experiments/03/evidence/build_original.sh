test ! -e "$O"
test "$(git -C "$M" rev-parse HEAD)" = eb7a177b9cbcb89742ec69b2545ab3af2ea31a80
git -C "$M" archive HEAD models/ops | tar -x -C FusionTrack_code
cp "$D/LICENSE" recovery/Deformable-DETR.LICENSE
cmp "$M/LICENSE" recovery/MeMOTR.LICENSE
diff -r "$M/models/ops" "$O"
git add -f FusionTrack_code/models/ops recovery/Deformable-DETR.LICENSE
git -c user.name="FusionTrack Reproduction" -c user.email="reproduction@localhost" commit -m '03: restore MCG-NJU/MeMOTR models/ops at eb7a177b9cbcb89742ec69b2545ab3af2ea31a80 with Deformable-DETR license (11169a6)'
git diff --binary HEAD^ HEAD > "$R/patches/01_source.patch"
cd "$O"
export B="$W/original"
mkdir "$B"
PYTHONPATH="$T" python -u -c 'import guard,runpy;runpy.run_path("setup.py",run_name="__main__")' build_ext --build-temp "$B/obj" --build-lib "$B/lib"
sha256sum "$B/lib/"*.so
