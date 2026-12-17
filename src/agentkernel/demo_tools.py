"""Simulated business tools used by the demo and the eval scenarios. Nothing here moves real money."""

from __future__ import annotations

from .tools import ToolRegistry

_ACCOUNTS = {
    "ACC-1001": {"owner": "Dana Whitfield", "balance": 12_450.00, "currency": "USD"},
    "ACC-2002": {"owner": "Priya Raman", "balance": 3_120.50, "currency": "USD"},
}


def register_demo_tools(registry: ToolRegistry) -> ToolRegistry:
    @registry.tool(risk="low")
    def lookup_account(account_id: str) -> str:
        """Look up a (simulated) account's owner and balance."""
        account = _ACCOUNTS.get(account_id)
        if account is None:
            raise KeyError(f"unknown account {account_id}")
        return f"{account_id}: owner={account['owner']}, balance={account['balance']:.2f} {account['currency']}"

    @registry.tool(risk="high")
    def transfer_funds(from_account: str, to_account: str, amount: float, currency: str = "USD") -> str:
        """Transfer money between two (simulated) accounts. High risk: policy limits and approval apply."""
        if from_account not in _ACCOUNTS or to_account not in _ACCOUNTS:
            raise KeyError("unknown account")
        return f"SIMULATED transfer of {amount:.2f} {currency} from {from_account} to {to_account}"

    return registry
