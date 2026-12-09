# Copyright (c) 2026, Minghua Shen.

"""ATK constraint plugin: expose the frozen manifest as real ATK cases."""

import json

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig, InputCaseConfig

from specs import API_TYPE, GENERATOR, ROOT, VERSION, APIS, input_names, shapes


@GENERATOR_REGISTRY.register(GENERATOR)
class FlashCases(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        api = next(k for k, v in APIS.items() if config.name.endswith(v))
        self.cases = json.loads((ROOT / "manifests" / f"{api}.json").read_text())
        self.length = len(self.cases)

    def generate(self):
        spec = self.cases[self.index]
        inputs = [
            InputCaseConfig(
                name=name,
                type="tensor",
                dtype=spec["dtype"],
                shape=shape,
                range_values=[-1, 1],
                align_32B=True,
            )
            for name, shape in zip(input_names(spec), shapes(spec))
        ]
        inputs.append(
            InputCaseConfig(
                name="case_spec",
                type="attr",
                dtype="string",
                range_values=json.dumps(spec, sort_keys=True),
            )
        )
        case = CaseConfig(
            id=spec["id"],
            default_seed=spec["seed"],
            name=self.config.name,
            version=VERSION,
            api="pytorch",
            api_type=API_TYPE,
            standard=self.config.standard,
            backward=False,
            inputs=inputs,
        )
        self.index += 1
        return case
