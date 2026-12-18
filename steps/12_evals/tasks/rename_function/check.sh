! grep -rn "calc" --include=*.py . && [ "$("$PYTHON" cart.py)" = "18.0" ]
