"""vLLM CPU: ppN and tgN@dD as athanor bench and llama-bench name them.

Usage: vllm_cpu_bench.py <model_dir> <prompts> <depths> <gen> <reps> <warmup>
(comma-separated lists; an empty string for none). Run by tools/dev/cpu_suite.sh.

ppN:    a prompt of N pseudo-random token ids, max_tokens=1;
        prefill time = first_token_ts - scheduled_ts (engine-core clock).
tgN@dD: a prompt of D+1 ids, N+1 tokens with ignore_eos;
        decode rate = N / (last_token_ts - first_token_ts).
Prefix caching is off and every run gets new ids. Prints one JSON line per test.
"""
import json, random, statistics, sys, time

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


T_START = time.time()


def main():
    model = sys.argv[1]
    prompts = [int(x) for x in sys.argv[2].split(",") if x]
    depths = [int(x) for x in sys.argv[3].split(",") if x != ""]
    gen, reps, warmup = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    ctx = max([p + 8 for p in prompts] + [d + gen + 8 for d in depths])
    llm = LLM(model=model, dtype="bfloat16", max_model_len=ctx, enable_prefix_caching=False,
              disable_log_stats=False, max_num_seqs=1, seed=0,
              limit_mm_per_prompt={"image": 0, "video": 0})
    rng = random.Random(1)

    t_ready = time.time()
    print(json.dumps({"startup_s": round(t_ready - T_START, 1)}), flush=True)

    def run(n_prompt, max_tokens):
        ids = [rng.randrange(1000, 150000) for _ in range(n_prompt)]
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
        out = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)[0]
        m = out.metrics
        assert len(out.outputs[0].token_ids) == max_tokens
        return m

    def report(name, vals, unit):
        vals_sorted = sorted(vals)
        print(json.dumps({"test": name, unit: {"median": statistics.median(vals), "min": vals_sorted[0],
                                               "max": vals_sorted[-1], "runs": vals}}), flush=True)

    for p in prompts:
        v = []
        for i in range(warmup + reps):
            m = run(p, 1)
            if i >= warmup:
                v.append(p / (m.first_token_ts - m.scheduled_ts))
        report(f"pp{p}", v, "tokens_per_s")
    for d in depths:
        v = []
        for i in range(warmup + reps):
            m = run(d + 1, gen + 1)
            if i >= warmup:
                v.append(gen / (m.last_token_ts - m.first_token_ts))
        report(f"tg{gen}@d{d}", v, "tokens_per_s")
    print(json.dumps({"measured_s": round(time.time() - t_ready, 1)}), flush=True)


if __name__ == "__main__":
    main()
