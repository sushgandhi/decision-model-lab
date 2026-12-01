I’d reserve roughly $100 for both models, assuming one diagnosis per model per incident across all 735 cases, using compact summaries—not raw telemetry or investigation loops.

┌──────────────────────────┬─────────────────────────────────────┐
│ Model                    │                  Estimated API cost │
├──────────────────────────┼─────────────────────────────────────┤
│ Decision 1.1             │ Approximately $0.50–$2, provisional │
├──────────────────────────┼─────────────────────────────────────┤
│ GPT-5.6 Sol              │               Approximately $40–$70 │
├──────────────────────────┼─────────────────────────────────────┤
│ Combined planning budget │            About $100 with headroom │
└──────────────────────────┴─────────────────────────────────────┘

Basis: I used our recorded GPT usage and the sizes of all 270 prepared RE2 packets. Extrapolation suggests 5.7–11.5 million input tokens and roughly 375,000 output tokens, including reasoning. At the conservative public GPT pricing of $5/M input and $30/M output, that is approximately $40–$69.

The Decision estimate assumes the published Decision-family rate of $0.042/M input tokens; we still need to confirm your specific 1.1 deployment meter.

Important: RE1/RE3 packet formats aren’t implemented yet, especially RE3’s log evidence. Also, $100 is not a hard ceiling: if every GPT response exhausted the configured 8,192-output-token allowance, GPT alone could approach $210–$240.

I haven’t started any new inference calls.