import os

def test_check_artifacts():
    """Memastikan semua file output berhasil dibuat."""
    assert os.path.exists("metrics.txt")
    assert os.path.exists("correlation_heatmap.png")
    assert os.path.exists("actual_vs_predicted.png")

def test_model_accuracy():
    """Memastikan R2 Score tidak bernilai negatif (model valid)."""
    with open("metrics.txt", "r") as f:
        content = f.read()
        for line in content.split("\n"):
            if "R2 Score" in line:
                r2 = float(line.split(":")[1].strip())
                break

    assert r2 > 0, f"Model gagal memenuhi standar kualitas (R2: {r2})"