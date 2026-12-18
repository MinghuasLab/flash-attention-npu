# Copyright (c) 2026, Minghua Shen.

"""ATK execution plugin for the standard double benchmark."""

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from execution import case_dir, run_npu, save_tensor, write_json
from reference import compute_reference
from standard_accuracy import register_case_reporting, run_accuracy_api


register_case_reporting(case_dir, write_json)


@register("flash_fa2")
class FlashApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        if not with_output:
            return None
        return run_accuracy_api(self, run_npu, compute_reference, case_dir, save_tensor, write_json)
