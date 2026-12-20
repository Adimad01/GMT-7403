"""MLflow pyfunc wrapper for a registered LoRA adapter (models-from-code).

Logged by tracking.register_adapter. Loading a registered version gives a model
that takes prompts and returns the completions of the base model with the
adapter attached:

    import mlflow
    mlflow.set_tracking_uri("sqlite:///02_text_to_triplets/mlflow.db")
    m = mlflow.pyfunc.load_model("models:/triplet-topological-lora@champion")
    m.predict(["<prompt built by a strategy>"])

For the evaluation grid, use the adapter directory with ``cli run --adapter``
as before (``mlflow artifacts download`` gives it back from the registry):
that path keeps the strategies, parsing and resume logic.
"""
from __future__ import annotations

import mlflow
from mlflow.pyfunc import PythonModel


class LoraAdapterModel(PythonModel):
    def load_context(self, context):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base = context.model_config["base_model"]
        self.tok = AutoTokenizer.from_pretrained(base)
        kwargs = {"dtype": torch.bfloat16, "device_map": "auto"}
        try:
            from transformers import Mxfp4Config
            kwargs["quantization_config"] = Mxfp4Config(dequantize=True)
        except ImportError:
            pass
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        self.model = PeftModel.from_pretrained(
            model, context.artifacts["adapter"]).merge_and_unload().eval()
        self.torch = torch

    def predict(self, context, model_input: list[str], params=None) -> list[str]:
        params = params or {}
        prompts = [model_input] if isinstance(model_input, str) else list(model_input)
        out = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt").to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(
                    **ids, max_new_tokens=int(params.get("max_new_tokens", 1024)),
                    do_sample=True, temperature=float(params.get("temperature", 0.1)),
                    pad_token_id=self.tok.eos_token_id)
            out.append(self.tok.decode(gen[0][ids["input_ids"].shape[-1]:],
                                       skip_special_tokens=True).strip())
        return out


mlflow.models.set_model(LoraAdapterModel())
