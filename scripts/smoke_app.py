"""Exercise the Streamlit entry point after training."""
from streamlit.testing.v1 import AppTest
from pathlib import Path

def main():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.message for e in at.exception]
    at.button(key="FormSubmitter:customer_form-Score customer").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.label == "Calibrated churn probability" for m in at.metric)
    budget = next(n for n in at.number_input if n.label == "Campaign budget (currency units)")
    budget.set_value(0.0).run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.label == "Contacts" and m.value == "0" for m in at.metric)
    print("Streamlit: load, individual scoring, and zero-budget behavior passed")

if __name__ == "__main__":
    main()
