"""Actual LangGraph persistence shared by the audit and grounded-QA graphs.

Only JSON task references belong in graph state. Documents and model responses
remain in the application artifact store, and credentials stay in closures.
"""
import sqlite3
from importlib.metadata import version

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langsmith import tracing_context

from .models import digest

ENGINE = 'langgraph'


def mark_node(store, task_id, flow, node, status):
    store.event(task_id, 'graph_node', {'engine': ENGINE, 'flow': flow, 'node': node, 'status': status})


def invoke_persisted(store, task_id, flow, revision, builder, initial, restart=False):
    """Resume pending graph work, or start a graph for a new input generation.

    Never use a new input to resume a failed run: LangGraph's ``None`` input
    resumes the recorded next node. Side effects must still be idempotent.
    """
    thread_id = '%s:%s:%s' % (flow, task_id, digest(revision)[:24])
    config = {'configurable': {'thread_id': thread_id}, 'recursion_limit': 64}
    connection = sqlite3.connect(str(store.root / 'langgraph.sqlite'), timeout=30, check_same_thread=False)
    try:
        saver = SqliteSaver(connection, serde=JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=[]))
        graph = builder.compile(checkpointer=saver)
        previous = graph.get_state(config)
        # Mermaid generation is local; no renderer or external service needed.
        graph_dir = store.root / 'graphs'
        graph_dir.mkdir(parents=True, exist_ok=True)
        (graph_dir / (flow + '.mmd')).write_text(graph.get_graph().draw_mermaid(), encoding='utf-8')
        registry = {'engine': ENGINE, 'version': version('langgraph'), 'flow': flow, 'thread_id': thread_id,
                    'revision': revision, 'next': list(previous.next), 'checkpoint': bool(previous.values)}
        store.save(task_id, 'graph_' + flow, registry)
        action = 'resume' if previous.next else 'cached' if previous.values and not restart else 'start'
        store.event(task_id, 'graph_run', {'flow': flow, 'thread_id': thread_id, 'action': action})
        try:
            with tracing_context(enabled=False):
                if previous.next:
                    result = graph.invoke(None, config)
                elif previous.values and not restart:
                    result = previous.values
                else:
                    result = graph.invoke(initial, config)
        finally:
            current = graph.get_state(config)
            registry.update(next=list(current.next), checkpoint=bool(current.values),
                            state_keys=sorted(current.values or {}))
            store.save(task_id, 'graph_' + flow, registry)
        return dict(result)
    finally:
        connection.close()
