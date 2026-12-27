export LIB="$W/compat/lib" SHA=$(awk '/^[0-9a-f]+  .*\.so$/{print $1}' "$W/build_compatibility.log")
python -Bu "$T/check.py" import
