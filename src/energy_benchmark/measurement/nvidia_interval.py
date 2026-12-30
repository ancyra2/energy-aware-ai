"""Version 1 G collector: interval telemetry without cumulative-energy polling.

Construction/import does not query NVML. The caller owns session shutdown and
must stop the collector first. Endpoint reads remain in TreatmentTelemetry.
"""
import ctypes as c
import math
import threading
import time

PROTOCOL = 'nvml-g-collector-v1'

def require(ok, message):
    if not ok:
        raise ValueError(message)

class Utilization(c.Structure):
    _fields_=[('gpu',c.c_uint),('memory',c.c_uint)]

# Same insertion order, API symbols, types and arguments as the original F sampler.
QUERIES=(
 ('utilization_percent','nvmlDeviceGetUtilizationRates',Utilization,()),
 ('power_limit_mw','nvmlDeviceGetPowerManagementLimit',c.c_uint,()),
 ('power_mw','nvmlDeviceGetPowerUsage',c.c_uint,()),
 ('sm_clock_mhz','nvmlDeviceGetClockInfo',c.c_uint,(1,)),
 ('memory_clock_mhz','nvmlDeviceGetClockInfo',c.c_uint,(2,)),
 ('pstate','nvmlDeviceGetPerformanceState',c.c_uint,()),
 ('temperature_c','nvmlDeviceGetTemperature',c.c_uint,(0,)),
 ('clock_event_reasons','nvmlDeviceGetCurrentClocksThrottleReasons',c.c_ulonglong,()),
)

class NvidiaIntervalCollector:
    """G query mask, using the caller-owned endpoint session and handle."""
    def __init__(self,counter,period=.1,clock_ns=time.perf_counter_ns):
        require(math.isfinite(period) and period > 0, 'Positive finite period required')
        self.reader=lambda q:scalar(counter,q,clock_ns)
        self.period,self.clock_ns=period,clock_ns
        self.rows=[];self.stop_event=threading.Event();self.thread=None;self.failure=None
    def tick(self):
        before=self.clock_ns()
        fields={q[0]:self.reader(q) for q in QUERIES}
        row={'cycle_before_ns':before,'cycle_after_ns':self.clock_ns(),'fields':fields}
        self.rows.append(row);return row
    def loop(self):
        try:
            while not self.stop_event.is_set():
                start=time.perf_counter();self.tick()
                self.stop_event.wait(max(0,self.period-(time.perf_counter()-start)))
        except BaseException as e:self.failure=f'{type(e).__name__}: {e}'
    def start(self):
        require(self.thread is None,'Observer already started')
        self.thread=threading.Thread(target=self.loop,name='nvml-query-observer',daemon=True);self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=10)
        require(self.thread is None or not self.thread.is_alive(),'Observer failed to stop; no shutdown while queries are live')

def scalar(counter,spec,clock_ns=time.perf_counter_ns):
    key,name,ctype,extra=spec;value=ctype();before=clock_ns()
    try:
        counter._call(name,[c.c_void_p,*[c.c_uint for _ in extra],c.POINTER(ctype)],counter.handle,*extra,c.byref(value))
        raw=value.value if hasattr(value,'value') else {k:getattr(value,k) for k,_ in value._fields_}
        return {'value':raw,'reason':None,'before_ns':before,'after_ns':clock_ns()}
    except OSError as e:return {'value':None,'reason':str(e),'before_ns':before,'after_ns':clock_ns()}

