#!/bin/sh
set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

detect_platform() {
    if [ -n "${BST_PLATFORM:-}" ]; then
        echo "$BST_PLATFORM" | tr '[:upper:]' '[:lower:]'
        return
    fi
    _info=""
    for _f in /proc/device-tree/compatible /proc/device-tree/model /etc/os-release; do
        [ -r "$_f" ] && _info="$_info $(tr '\000' ' ' < "$_f" 2>/dev/null || true)"
    done
    _info="$_info $(uname -a 2>/dev/null || true)"
    case "$(printf '%s' "$_info" | tr '[:upper:]' '[:lower:]')" in
        *a1000*) echo "a1000" ;;
        *)       echo "c1200" ;;
    esac
}

PLATFORM=""
if [ "${1:-}" = "a1000" ] || [ "${1:-}" = "-A1000" ] || [ "${1:-}" = "-a1000" ]; then
    PLATFORM="a1000"; shift
elif [ "${1:-}" = "c1200" ] || [ "${1:-}" = "-C1200" ] || [ "${1:-}" = "-c1200" ]; then
    PLATFORM="c1200"; shift
else
    PLATFORM=$(detect_platform)
fi

BIN=""
for cand in \
    "$SCRIPT_DIR/../prebuild/edgesam-$PLATFORM" \
    "$SCRIPT_DIR/build-$PLATFORM/edgesam-$PLATFORM" \
    "$SCRIPT_DIR/build/edgesam-$PLATFORM" \
    "$SCRIPT_DIR/build/edgesam_seg"; do
    if [ -x "$cand" ]; then
        BIN="$cand"
        break
    fi
done
if [ -z "$BIN" ]; then
    echo "edgesam-$PLATFORM binary not found. Run ./build.sh $PLATFORM in SDK container first." >&2
    exit 1
fi

MODEL_ROOT="$SCRIPT_DIR/../../model/$PLATFORM"
PW_ROOT="$MODEL_ROOT"
[ ! -f "$PW_ROOT/edge_sam_prompt_weights.bin" ] && PW_ROOT="$SCRIPT_DIR/../../model/c1200"
IMG="${IMG:-$SCRIPT_DIR/../../test_data/truck.jpg}"
mkdir -p "$SCRIPT_DIR/output"

run_one() {
    v="$1"
    mode="$2"
    if [ "$mode" = "point" ]; then
        echo "============== Running EdgeSAM ($v, $PLATFORM, point prompt 500,375) =============="
        "$BIN" \
            --enc1 "$MODEL_ROOT/${v}_encoder_part1-$PLATFORM" \
            --enc2 "$MODEL_ROOT/${v}_encoder_part2-$PLATFORM" \
            --dec  "$MODEL_ROOT/${v}_decoder-$PLATFORM" \
            --pw   "$PW_ROOT/${v}_prompt_weights.bin" \
            -i "$IMG" \
            --point 500,375 \
            -o "$SCRIPT_DIR/output/${v}_truck_point.jpg" \
            -w 5 -n 20
    else
        echo "============== Running EdgeSAM ($v, $PLATFORM, box prompt 75,275,1725,850) =============="
        "$BIN" \
            --enc1 "$MODEL_ROOT/${v}_encoder_part1-$PLATFORM" \
            --enc2 "$MODEL_ROOT/${v}_encoder_part2-$PLATFORM" \
            --dec  "$MODEL_ROOT/${v}_decoder-$PLATFORM" \
            --pw   "$PW_ROOT/${v}_prompt_weights.bin" \
            -i "$IMG" \
            --box 75,275,1725,850 \
            -o "$SCRIPT_DIR/output/${v}_truck_box.jpg" \
            -w 5 -n 20
    fi
}

case "${1:-edge_sam}" in
    --all)
        run_one edge_sam box
        run_one edge_sam point
        run_one edge_sam_3x box
        ;;
    --point)
        run_one "${2:-edge_sam}" point
        ;;
    *)
        run_one "${1:-edge_sam}" "${2:-box}"
        ;;
esac
