#!/bin/bash
# Hace el paquete que se descarga: una carpeta kartlab/ con el programa, lo que lee y las
# licencias.
# Uso: empaquetar.sh <programa ya compilado> <paquete .zip o .tar.gz>
set -euo pipefail

program="$(realpath "$1")"
package="$(realpath -m "$2")"
here="$(realpath "$(dirname "$0")")"
cd "$here/../.."

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/kartlab"
# Solo lo que está en git: nada de lo que haya guardado quien lo ejecuta
git archive HEAD assets configs tracks LICENSE | tar -x -C "$work/kartlab"
cp "$program" "$here/LEEME.txt" "$work/kartlab"
bash "$here/licencias.sh" > "$work/kartlab/LICENCIAS.txt"

cd "$work"
rm -f "$package"
case "$package" in
  # El tar de Windows sabe hacer zip
  *.zip) "$SYSTEMROOT/System32/tar.exe" -a -c -f "$(cygpath -w "$package")" kartlab ;;
  *) tar -c -z --owner=0 --group=0 -f "$package" kartlab ;;
esac
echo "$package: $(du -h "$package" | cut -f1)"
