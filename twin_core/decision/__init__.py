"""Decision layer: forecast the swing of candidate routes, decide GO / NO-GO and the fastest safe
route, and send it back to the drone. ``routes``, ``metrics`` and ``api`` are the shared contract
used by the decision code and by the surrogate."""
