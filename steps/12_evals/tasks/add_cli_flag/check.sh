[ "$("$PYTHON" greet.py Ada)" = "Hello, Ada!" ] && [ "$("$PYTHON" greet.py Ada --shout)" = "HELLO, ADA!" ]
