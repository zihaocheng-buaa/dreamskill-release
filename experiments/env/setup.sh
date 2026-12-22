#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD/workspace/eval-sdk"
mkdir -p "$root"
build=$(mktemp -d "$root/build.XXXXXXXX")
trap 'rm -rf "$build"' EXIT

build_sdk() {
    local source=$1 revision=$2 destination=$3
    mkdir "$build/$destination"
    git -C "$source" archive "$revision" | tar -xf - -C "$build/$destination"
    uv build --wheel --out-dir "$build/wheels" "$build/$destination"
}

build_sdk "${AUTOSKILL_REPO:-references/AutoSkill}" 94c47ca488d4ba4117d20272e66d49b9877e68cf autoskill
build_sdk "${SKILLOPT_REPO:?Set SKILLOPT_REPO to a local microsoft/SkillOpt checkout}" af8f9efbde6e9d0b6dddb79e6e1241f950ed706f skillopt

python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    uv venv --python 3.12 "$root/.venv"
fi
lock=experiments/env/requirements.txt
if [[ $(uname -sm) != "Darwin arm64" ]]; then
    uv export --locked --extra l3 --no-emit-project --no-hashes --no-annotate --no-header > "$build/base.txt"
    lock="$root/requirements.txt"
    uv pip compile --python "$python" --only-binary :all: --generate-hashes -o "$lock" \
        experiments/env/sdk.in "$build/base.txt" >/dev/null
fi
uv pip sync --python "$python" --require-hashes --only-binary :all: "$lock"
uv pip install --python "$python" --no-deps "$build"/wheels/*.whl -e .
uv pip check --python "$python"
