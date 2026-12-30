"""Offline Pi V6 audit schema repair; sealed acquisition code stays unchanged.

The original auditor reads cooldown_admission as a flat record. The unchanged
energy writer stores that record at cooldown_admission.record. Only an in-memory
view of an energy summary is adapted; no source JSON or sealed file is rewritten.
"""
import argparse
from pathlib import Path

import pi_v6_prospective as pi
from prospective_v6_input_adapter_v2 import bind

VERSION = 'v6-pi-audit-v2-20261104'
SOURCES = (
    'scripts/audit_pi_v6_v2.py',
    'tests/test_pi_v6_audit_v2.py',
    'docs/PI_V6_AUDIT_V2.md',
)


def read_audit_view(path):
    """Expose exactly the writer's nested cooldown record to the old auditor."""
    value = pi.read(path)
    if isinstance(value, dict) and value.get('result_type') == 'prospective_energy_run':
        admission = value.get('cooldown_admission')
        pi.require(isinstance(admission, dict) and isinstance(admission.get('record'), dict),
                   'Missing canonical cooldown_admission.record')
        record = admission['record']
        required = {'cooldown_threshold_c', 'cooldown_threshold_met', 'timed_out'}
        pi.require(required <= record.keys() and not required.intersection(admission),
                   'Incomplete or ambiguous canonical cooldown record')
        return {**value, 'cooldown_admission': dict(record)}
    return value


def audit_stage(stage, root=pi.ROOT):
    # All original order, hashes, raw linkage, precision, counts and thermal
    # predicates execute unchanged. File digests always cover original bytes.
    return bind(pi.audit_stage, read=read_audit_view)(stage, root)


def provenance(root):
    root = Path(root).resolve()
    return {
        'version': VERSION,
        'canonical_cooldown_path': 'cooldown_admission.record',
        'adaptation': 'in_memory_view_only',
        'sealed_acquisition_source_sha256': pi.digest(root/'scripts/pi_v6_prospective.py'),
        'source_hashes': {name: pi.digest(root/name) for name in SOURCES},
        'forecast_seal_sha256': pi.PREDICTION_SEAL,
        'registration_seal_sha256': pi.digest(root/pi.REG/'seal.json'),
        'no_acquisition_or_refit': True,
    }


def audit(stage, root=pi.ROOT):
    root = Path(root).resolve()
    pi.require(stage in ('readiness', 'main'), 'Select readiness or main audit')
    repair = provenance(root)
    # Readiness receipt retains its existing consumer schema; the extra field
    # identifies this audit implementation without altering the acquisition seal.
    def save_receipt(path, value):
        if Path(path).resolve() == root/pi.RECEIPT:
            value = {**value, 'audit_compatibility': repair}
        pi.save(path, value)

    if stage == 'readiness':
        # Re-audit raw files even when a receipt is already present.
        if (root/pi.RECEIPT).exists():
            pi.require(pi.read(root/pi.RECEIPT).get('audit_compatibility') == repair,
                       'Existing readiness audit provenance differs; preserve receipt')
            audit_stage(stage, root)
        function = bind(pi.audit_readiness, audit_stage=audit_stage, save=save_receipt)
    else:
        function = bind(pi.audit_main, audit_stage=audit_stage)
    result = function(root)
    output = root/pi.RESULTS/stage/'audit-v2-provenance.json'
    evidence = root/(pi.RECEIPT if stage == 'readiness' else pi.RESULTS/'main/evaluation.json')
    record = {**repair, 'stage': stage, 'audit_output': str(evidence.relative_to(root)),
              'audit_output_sha256': pi.digest(evidence)}
    if output.exists():
        pi.require(pi.read(output) == record, 'Existing audit provenance differs')
    else:
        pi.save(output, record)
        output.chmod(0o444)
    return {**result, 'audit_version': VERSION, 'audit_provenance': str(output)}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', choices=('readiness', 'main'), required=True)
    args = parser.parse_args(argv)
    import json
    print(json.dumps(audit(args.stage), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(cli())
