"""User-facing research tools composed from versioned paper tasks."""
from .report import write_json
from .workspace import followup, validate_snapshot


def locate_evidence(store, task_id, question, retrieval_session=None, max_chars=12000):
    from .retrieval import retrieve
    # Separate task keeps the earlier question/report immutable.
    result = followup(store, task_id, question)
    tid = result['task_id']
    try:
        units = store.stage(tid, 'ingest')['paper']['units']
        located = retrieve(units, question, max_chars, session=retrieval_session)
        store.save(tid, 'evidence_search', located)
        path = store.task_dir(tid) / 'evidence_search.json'
        write_json(path, located)
        store.event(tid, 'retrieval', located['trace'])
        # Regenerate the main report with the real retrieval ledger/evidence.
        from .workflow import run_task
        run_task(store, tid)
        return {**result, 'located': located, 'evidence_path': str(path)}
    except (ValueError, OSError) as error:
        store.status(tid, 'failed')
        store.event(tid, 'failure', {'stage': 'evidence_search', 'message': str(error)})
        raise
