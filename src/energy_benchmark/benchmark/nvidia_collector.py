"""Explicit G adapter for new protocols; historical campaigns are unchanged."""
import time

from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry
from energy_benchmark.measurement.nvidia_interval import NvidiaIntervalCollector, PROTOCOL, QUERIES


class CollectorTelemetry(TreatmentTelemetry):
    """Use with before_measured=telemetry.start_energy in run_real_data.

    Starts before the first temperature/warm-up boundary, preserving inherited
    endpoint placement. Call finish after publishing inference and sidecars;
    call close in finally before closing the shared counter. Neither closes NVML.
    """
    def __init__(self, counter):
        super().__init__(counter, True)
        self.collector = NvidiaIntervalCollector(counter, period=.1)
        self.finished = False

    def sample(self):
        if self.collector.thread is None:
            self.collector.start()
        return super().sample()

    def finish(self):
        if self.finished:
            raise ValueError('Collector already finished')
        if self.count != 3 or len(self.endpoint_calls) != 2:
            raise ValueError('Expected three boundaries and two energy endpoints')
        time.sleep(1.2)
        self.close()
        if self.collector.failure:
            raise RuntimeError(self.collector.failure)
        self.finished = True
        return self.record()

    def close(self):
        self.collector.stop()

    def record(self):
        if self.collector.thread and self.collector.thread.is_alive():
            raise ValueError('Stop collector before serializing trace')
        return dict(schema_version='1.0', protocol=PROTOCOL, arm='G',
                    period_requested_s=self.collector.period, post_pipeline_tail_s=1.2,
                    query_order=[q[0] for q in QUERIES], rows=self.collector.rows,
                    failure=self.collector.failure, completed=self.finished,
                    interval_energy_queries=False, sensor_update_interval_known=False,
                    physical_validation=False)
