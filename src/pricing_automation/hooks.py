from kedro.framework.hooks import hook_impl
from pathlib import Path

class ProjectHooks:
    @hook_impl
    def before_pipeline_run(self, run_params, pipeline, catalog):
        for dataset_name in pipeline.datasets():
            try:
                dataset = catalog._datasets[dataset_name]
                filepath = getattr(dataset, '_filepath', None)
                if filepath:
                    path = Path(str(filepath)).expanduser().resolve().parent
                    path.mkdir(parents=True, exist_ok=True)
            except (KeyError, AttributeError):
                pass  # free inputs or in-memory datasets