#!/bin/bash
# make-rootfs.sh <dir>: copy into <dir> only what the engine image needs. Runs inside :base.
set -euo pipefail
export LC_ALL=C
root=$1

mkdir -p "$root/usr/lib" "$root/usr/bin" "$root/etc" "$root/root" "$root/opt"
ln -s usr/lib "$root/lib"
ln -s usr/lib "$root/lib64"
ln -s usr/bin "$root/bin"
ln -s lib "$root/usr/lib64"
ln -s bash "$root/usr/bin/sh"
install -d -m 1777 "$root/tmp"
cp -a /opt/faf "$root/opt/"

# For `podman exec` into a running container.
tools=(/usr/bin/bash /usr/bin/cat /usr/bin/ls)

# ldd does not see dlopen'ed libraries; the ones faf needs are also DT_NEEDED.
extra_libs=()  # Add full paths here if a non-DT_NEEDED dlopen dependency is ever introduced.
libs=("${extra_libs[@]}")
for binary in /opt/faf/bin/* "${tools[@]}"; do
    if ! deps=$(ldd "$binary" 2>&1); then
        grep -q 'not a dynamic executable' <<<"$deps" && continue # faf-supervisor is static
        echo "make-rootfs: ldd $binary: $deps" >&2
        exit 1
    fi
    if grep -q 'not found' <<<"$deps"; then
        echo "make-rootfs: missing libraries for $binary:" >&2
        grep 'not found' <<<"$deps" >&2
        exit 1
    fi
    while read -r lib; do
        libs+=("$lib")
    done < <(grep -oE '(^|[[:space:]])/[^ ]+' <<<"$deps" | tr -d '[:blank:]')
done
mapfile -t libs < <(printf '%s\n' "${libs[@]}" | sort -u)

for file in "${tools[@]}" "${libs[@]}" /etc/passwd /etc/group /etc/os-release /etc/faf-toolchain.json /usr/share/libdrm/amdgpu.ids; do
    mkdir -p "$root$(dirname "$file")"
    cp -L --preserve=mode "$file" "$root$file"
done

# Plain assignments, so that set -e sees pacman failures.
owners=$(realpath "${tools[@]}" "${libs[@]}" | xargs pacman -Qqo | sort -u)
mapfile -t packages <<<"$owners"
mkdir -p "$root/usr/share/licenses/spdx"
pacman -Q "${packages[@]}" >"$root/usr/share/faf-packages.txt"
for package in "${packages[@]}"; do
    texts=0
    if [[ -d /usr/share/licenses/$package ]]; then
        cp -a "/usr/share/licenses/$package" "$root/usr/share/licenses/"
        texts=1
    fi
    ids=$(pacman -Qi "$package" | sed -n 's/^Licenses *: //p' | tr -d '()')
    for id in $ids; do
        if [[ -f /usr/share/licenses/spdx/$id.txt ]]; then
            cp "/usr/share/licenses/spdx/$id.txt" "$root/usr/share/licenses/spdx/"
            texts=1
        fi
    done
    if ((!texts)); then
        echo "make-rootfs: no license text for $package" >&2
        exit 1
    fi
done
