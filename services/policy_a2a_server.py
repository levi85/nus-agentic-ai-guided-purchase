"""Policy-research specialist as an A2A service (m6_src2 pattern).

Run:  python services/policy_a2a_server.py   ->  http://127.0.0.1:8101/
Then: POLICY_A2A_URL=http://127.0.0.1:8101 guided-purchase
"""

from __future__ import annotations

import json

import uvicorn
from a2a.helpers import new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from starlette.applications import Starlette

from guided_purchase.graphs.policy_research import local_policy_report

PORT = 8101


class PolicyExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if not context.current_task:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(state=TaskState.TASK_STATE_WORKING,
                                    message=new_text_message("Retrieving procurement policy."))
        try:
            request = json.loads(" ".join(p.text for p in context.message.parts if p.text))
            report = local_policy_report(request["query"])
            await updater.add_artifact(
                name="specialist_report",
                parts=[new_text_part(json.dumps(report), media_type="application/json")],
            )
            await updater.update_status(state=TaskState.TASK_STATE_COMPLETED,
                                        message=new_text_message("Policy report returned."))
        except Exception as exc:
            await updater.update_status(state=TaskState.TASK_STATE_FAILED,
                                        message=new_text_message(f"{type(exc).__name__}: {exc}"))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError


def create_app() -> Starlette:
    card = AgentCard(
        name="Procurement Policy Specialist",
        description="Retrieves procurement-manual passages relevant to a purchase requirement.",
        version="0.1.0",
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=f"http://127.0.0.1:{PORT}/",
                                             protocol_version="1.0")],
        skills=[AgentSkill(id="policy_research", name="Policy research",
                           description="RAG over the procurement manual.", tags=["procurement", "policy"],
                           examples=['{"query": "thresholds for buying laptops"}'],
                           input_modes=["application/json"], output_modes=["application/json"])],
    )
    handler = DefaultRequestHandler(agent_executor=PolicyExecutor(), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/"))


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=PORT)
