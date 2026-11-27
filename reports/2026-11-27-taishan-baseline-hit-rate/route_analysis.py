"""Count fixed-resident hits on a verified autoregressive decode history."""


class Trace:
    def __init__(self, residents, experts=256, topk=6):
        if not residents or any(len(row) != 32 or len(set(row)) != 32 or
                                any(type(e) is not int or not 0 <= e < experts for e in row)
                                for row in residents):
            raise ValueError('Expected 32 distinct resident experts per layer')
        self.residents = [list(row) for row in residents]
        self.experts, self.topk = experts, topk
        self.inputs = []
        self.routes = [[] for _ in residents]

    def observe(self, layer, ids):
        ids = list(ids)
        if (not 0 <= layer < len(self.routes) or len(ids) != self.topk or
                any(type(e) is not int or not 0 <= e < self.experts for e in ids)):
            raise ValueError('Invalid logical expert routes')
        self.routes[layer].append(ids)

    def export(self):
        counts = [len(row) for row in self.routes]
        if not self.inputs or counts != [len(self.inputs)] * len(counts):
            raise ValueError(f'Incomplete layer callbacks: inputs={len(self.inputs)}, layers={counts}')
        return dict(resident_experts=self.residents, decode_input_ids=self.inputs,
                    layer_routes=self.routes, experts=self.experts, topk=self.topk)


def analyze(trace, output_ids):
    residents, routes, inputs = (trace[key] for key in
                                  ('resident_experts', 'layer_routes', 'decode_input_ids'))
    layers, topk, experts = len(residents), trace['topk'], trace['experts']
    if layers != 43 or topk != 6 or experts != 256:
        raise ValueError('Unexpected model geometry')
    checked = Trace(residents, experts, topk)
    if len(routes) != layers or any(len(row) != len(inputs) for row in routes):
        raise ValueError('Unmatched layer/step observations')
    for layer, rows in enumerate(routes):
        for ids in rows:
            checked.observe(layer, ids)
    expected = output_ids[:-1]
    steps = len(expected)
    if steps < 1 or len(inputs) not in (steps, steps + 1) or inputs[:steps] != expected:
        raise ValueError('Recorded decode inputs do not match generated token history')
    if len(inputs) > steps and inputs[steps:] != output_ids[-1:]:
        raise ValueError('Unexpected scheduled decode beyond output budget')
    masks = [set(row) for row in residents]

    def section(start, end):
        hits_by_layer = [sum(e in masks[layer] for ids in rows[start:end] for e in ids)
                         for layer, rows in enumerate(routes)]
        choices = (end - start) * layers * topk
        hits = sum(hits_by_layer)
        return dict(first_decode_step=start + 1, last_decode_step=end,
                    steps=end - start, hits=hits, choices=choices,
                    hit_rate=hits / choices, layer_hits=hits_by_layer)

    windows = [(0, min(32, steps)), (0, min(992, steps))]
    windows += [(a, min(b, steps)) for a, b in
                ((0, 64), (64, 256), (256, 512), (512, 1000), (992, 1000)) if a < steps]
    return dict(passed=True, full_decode=section(0, steps),
                windows={f'{a+1}-{b}': section(a, b) for a, b in windows},
                scheduled_decode_steps=len(inputs), counted_decode_steps=steps,
                extra_scheduled_steps=len(inputs) - steps,
                generated_token_history_verified=True,
                interpretation='Expert-choice coverage of a fixed per-request prefill top-32 set')
