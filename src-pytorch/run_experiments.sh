#!/bin/bash
# Full experiment grid:
#   test station (1-10) x target soil moisture depth x horizon (window = offset) x predictor set
# Each main.py run trains every model in MODELS and saves its own model files.
#
# Run a subset by overriding the lists, e.g.:
#   STATIONS="6 7" HORIZONS="24" TARGETS="SWC_20" ./run_experiments.sh

MODELS="LSTM,BiLSTM,RNN,CNN,AttentionLSTM,Autoregressive,attentiononly,transformer,multiheadlstm,baseline"
STATIONS=${STATIONS:-$(seq 1 10)}
TARGETS=${TARGETS:-"SWC_5 SWC_10 SWC_20 SWC_50"}
HORIZONS=${HORIZONS:-"24 48 72 168"}
EPOCHS=100
PATIENCE=30
FAILED_LOG="failed_runs.log"

# Predictor sets for one target depth (e.g. SWC_20). The target's own depth is always included.
predictor_sets() {
    local t=$1
    echo "$t"
    echo "$t,Tair"
    echo "$t,Ppt"
    echo "$t,Ppt,Tair"
    echo "$t,Ppt,Tair,Wx,Wy"
    echo "$t,Ppt,Tair,Wx,Wy,YearSin,YearCos"
    echo "SWC_5,SWC_10,SWC_20,Ppt,Tair"
    echo "SWC_5,SWC_10,SWC_20,Ppt,Tair,Wx,Wy,Srad,YearSin,YearCos"
}

for H in $HORIZONS; do
    for TEST in $STATIONS; do
        for T in $TARGETS; do
            while IFS= read -r P; do
                echo "=== test station $TEST | target $T | window=offset=${H}h | predictors $P ==="
                python3 main.py --target_station "$TEST" \
                    --window_size "$H" --offset "$H" \
                    --epochs "$EPOCHS" --patience "$PATIENCE" \
                    --predictors "$P" --predict_features "$T" \
                    --model_names "$MODELS" \
                    || echo "FAILED: station=$TEST target=$T horizon=$H predictors=$P" >> "$FAILED_LOG"
            done < <(predictor_sets "$T")
        done
    done
done
