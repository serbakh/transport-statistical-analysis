"""Сумісний запуск контролю для нових добових рекомендацій."""
import runpy

if __name__ == "__main__":
    runpy.run_module("ten_controls", run_name="__main__")
