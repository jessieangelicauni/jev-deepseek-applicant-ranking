from models import RunConfig


def test_runconfig_full(tmp_path):
    cfg = RunConfig.full(tmp_path)
    assert cfg.job_filter is None


def test_job_filter_parsing(monkeypatch, tmp_path):
    monkeypatch.setenv("CANDIDATE_RANKING_JOB_FILTER", "devops-engineer, data-engineer")
    from pipeline import load_env

    cfg = load_env(RunConfig.full(tmp_path))
    assert cfg.job_filter == ["devops-engineer", "data-engineer"]
