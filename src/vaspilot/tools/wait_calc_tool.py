import numpy as np
import time
import asyncio
from typing import Type, Optional, Dict, Any, List, Union
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from fastmcp.client import Client

# 仍在排队或运行的状态；其他任何状态（completed、not_converged、failed、timeout、cancelled、
# out_of_memory、node_fail、error、unknown 等）都视为已结束，避免遇到未列出的状态时无限等待
IN_PROGRESS_STATUSES = {"submitted", "pending", "running"}
# 每 10 分钟查询一次 Slurm，避免频繁调用 squeue/sacct
POLL_INTERVAL_SECONDS = 600


class WaitCalcInput(BaseModel):
    """归档工具的输入模式"""
    calculation_ids: List[str] = Field(..., description="要检查的计算ID列表")
    max_wait_hours: float = Field(
        72.0,
        description="Maximum time to wait, in hours. Calculations still queued or running after "
                    "this are returned with their current status; call the tool again to keep waiting.",
    )

class WaitCalcTool(BaseTool):
    mcp_url: str = "http://localhost:8933/mcp"
    args_schema: Type[BaseModel] = WaitCalcInput
    
    def __init__(self, mcp_url: str):
        super().__init__(
            name="wait_calculations",
            description="检查计算任务状态并返回结果"
        )
        # 使用 object.__setattr__ 来绕过 Pydantic 验证
        self.mcp_url = mcp_url

    async def _check_status(self, calculation_ids: List[str]) -> Dict[str, Any]:
        async with Client(self.mcp_url) as client:
            # call tool
            tool_result = await client.call_tool("check_calculation_status", {"calculation_ids": calculation_ids})
        if tool_result.data is None:
            return {"error": "No result from check_calculation_status"}
        else:
            return tool_result.data

    def _run(self,
             calculation_ids: List[str],
             max_wait_hours: float = 72.0) -> Dict[str, Any]:
        """
        检查计算任务状态并返回结果
        
        Args:
            calculation_ids: 要检查的计算ID列表
            max_wait_hours: 最长等待时间（小时），超时后返回仍未结束任务的当前状态
        
        Returns:
            包含每个计算任务状态和结果的字典，格式为：
            {
                calculation_id: {
                    "slurm_id": "12345",
                    "calc_type": "relaxation",
                    "calculate_path": "/path/to/calculation",
                    "status": "running/completed/failed/error",
                    ... 其他结果数据
                }
            }
        """
        if not calculation_ids:
            return {}
        
        print(f"开始监控计算状态，计算ID列表: {calculation_ids}")
        
        # 维护已完成和最终结果的字典
        completed_results = {}
        pending_calc_ids = calculation_ids.copy()
        deadline = time.monotonic() + max_wait_hours * 3600
        
        while pending_calc_ids:
            try:
                # 只检查尚未完成的计算任务
                status_result = asyncio.run(self._check_status(pending_calc_ids))
                
                if "error" in status_result:
                    print(f"检查状态时出错: {status_result['error']}")
                    return status_result
                
                # 检查哪些计算已完成，移出待检查列表
                newly_completed = []
                for calc_id in pending_calc_ids.copy():
                    if calc_id in status_result:
                        status = status_result[calc_id].get("status", "unknown")
                        if status not in IN_PROGRESS_STATUSES:
                            # 任务已完成，保存结果并从待检查列表中移除
                            completed_results[calc_id] = status_result[calc_id]
                            newly_completed.append(calc_id)
                            pending_calc_ids.remove(calc_id)
                    else:
                        # 如果某个计算ID不在结果中，暂时保留在待检查列表中
                        pass
                
                # 统计当前状态
                running_count = len(pending_calc_ids)
                completed_count = len([r for r in completed_results.values() if r.get("status") == "completed"])
                failed_count = len(completed_results) - completed_count
                
                if newly_completed:
                    print(f"新完成的任务: {newly_completed}")
                
                print(f"状态检查结果: 运行中 {running_count}, 已完成 {completed_count}, 失败 {failed_count}")
                
                # 如果所有计算都已完成，返回结果
                if not pending_calc_ids:
                    print("所有计算任务已完成")
                    return completed_results
                
                # 超过最长等待时间：返回已结束的结果和仍在进行中的任务的当前状态
                if time.monotonic() + POLL_INTERVAL_SECONDS > deadline:
                    print(f"已等待超过 {max_wait_hours} 小时，停止等待，仍未结束: {pending_calc_ids}")
                    for calc_id in pending_calc_ids:
                        completed_results[calc_id] = status_result.get(calc_id, {"status": "unknown"})
                    return completed_results

                # 等待后继续检查
                print(f"还有 {len(pending_calc_ids)} 个任务未完成，等待{POLL_INTERVAL_SECONDS}秒后继续检查...")
                time.sleep(POLL_INTERVAL_SECONDS)
                
            except Exception as e:
                print(f"监控过程中发生错误: {str(e)}")
                return {"error": f"监控过程中发生错误: {str(e)}"}
        
        # 理论上不应该到达这里，但为了满足linter要求添加默认返回值
        return completed_results
        