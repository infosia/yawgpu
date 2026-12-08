# copy_tint_shim.cmake — run at build time (cmake -P) after the cargo build.
#
# libyawgpu links the Tint shim as `@rpath/libtint_shim.<ext>`. yawgpu-tint's
# build.rs builds the shim in a shared native tree
# (`<target>/<profile>/build/yawgpu-tint-native-<key>/build/`) and copies it next
# to libyawgpu; this script repeats that copy so the shim beside libyawgpu comes
# from the shared native tree even when cargo skipped the build script. When a
# target dir holds several native trees (one per native build key), the newest
# is taken. The examples' rpath includes the cargo target dir (where libyawgpu
# lives), so every example loads it without DYLD_LIBRARY_PATH / LD_LIBRARY_PATH.
#
# Inputs (passed via -D): TARGET_DIR (cargo target/profile dir, also the dest),
# SHIM_NAME (libtint_shim.dylib | libtint_shim.so).

# Shared native trees are searched first. The per-build-script `out/` locations
# are only a fallback: a target dir can keep shims there from before the shared
# tree existed, and their ABI no longer matches libyawgpu (an argument shift in
# yawgpu_tint_program_create).
file(GLOB _shims "${TARGET_DIR}/build/yawgpu-tint-native-*/build/${SHIM_NAME}")
if(NOT _shims)
    file(GLOB _shims
        "${TARGET_DIR}/build/yawgpu-tint-*/out/build/${SHIM_NAME}"
        "${TARGET_DIR}/build/yawgpu-tint-*/out/${SHIM_NAME}")
endif()

# Several native trees (one per native build key) or several build-script
# output dirs can exist, so pick the NEWEST by timestamp.
if(_shims)
    set(_shim "")
    set(_newest "")
    foreach(_candidate IN LISTS _shims)
        file(TIMESTAMP "${_candidate}" _ts "%Y%m%d%H%M%S")
        if(_ts STRGREATER _newest)
            set(_newest "${_ts}")
            set(_shim "${_candidate}")
        endif()
    endforeach()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${_shim}" "${TARGET_DIR}/${SHIM_NAME}")
    message(STATUS "copied Tint shim: ${_shim} -> ${TARGET_DIR}/${SHIM_NAME}")
else()
    message(STATUS "Tint shim ${SHIM_NAME} not found under ${TARGET_DIR}/build/yawgpu-tint-*/ (skipping copy)")
endif()
