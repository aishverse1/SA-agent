"""Plain-language record of why the agent believed the world changed."""


class EventLog:
    def __init__(self):
        self.events = []

    def add(self, step, kind, message, **details):
        self.events.append({"step": step, "kind": kind, "message": message, **details})

    def change(self, step, source, arm, before, after, count):
        self.add(step, "change",
                 f"{source}: arm {arm} averaged {after:.2f} over its last {count:.0f} "
                 f"pulls, against {before:.2f} before. Treating older estimates as weak hints.",
                 source=source, arm=arm, before=before, after=after, count=count)

    def rechecked(self, step, arm, before, after, count):
        self.add(step, "change",
                 f"Recheck: arm {arm}, which was not in use, averaged {after:.2f} over "
                 f"{count:.0f} rechecks, against {before:.2f} before. Updating that arm.",
                 source="Recheck", arm=arm, before=before, after=after, count=count)

    def confused(self, step, value):
        self.add(step, "change",
                 f"Uncertainty: had settled on an arm but choices are now spread out "
                 f"(U = {value:.2f}). Treating older estimates as weak hints.",
                 source="Uncertainty", value=value)

    def recognized(self, step, regime, probability):
        self.add(step, "match",
                 f"Fingerprint: this looks like regime #{regime + 1} seen earlier "
                 f"({probability:.0%} sure). Reusing what was learned there.",
                 regime=regime, probability=probability)

    def __str__(self):
        return "\n".join(f"[t={e['step']:4d}] {e['message']}" for e in self.events)
