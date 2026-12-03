import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

REPO = "https://github.com/nguyenminh20000/Litetorch-"
PIN = "8a51dbc60c9c1cd794c24da95d960f5e75949142"
PATCH_SHA256 = "d2ae3b382635db052c24966fc6024e42b1e9c424890f8bb9826120e576619e34"
PATCH_REPO_PATH = "tpu-real-foundation/P-BACKEND-tpu-real-foundation.patch"
SUITE_EXCLUDE = {"demo_run", "new_features_test", "production_features_test", "production_optimization_test"}

HARNESS_TEMPLATE = """cmake_minimum_required(VERSION 3.10)
project(litetorch_qa_build LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LT_ROOT "__LT_ROOT__")
include_directories(${LT_ROOT}/include)

file(GLOB_RECURSE ALL_SOURCES "${LT_ROOT}/src/*.cpp")
set(SOURCES "")
foreach(f ${ALL_SOURCES})
    if(f MATCHES "/src/bindings/" OR f MATCHES "/src/data/" OR f MATCHES "/src/backend/tpu/pjrt/")
    else()
        list(APPEND SOURCES ${f})
    endif()
endforeach()

find_package(Threads REQUIRED)

add_library(litetorch SHARED ${SOURCES})
target_link_libraries(litetorch PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)

file(GLOB TEST_SOURCES "${LT_ROOT}/tests/*.cpp")
foreach(test_source ${TEST_SOURCES})
    get_filename_component(test_name ${test_source} NAME_WE)
    if(test_name STREQUAL "demo_run" OR test_name STREQUAL "new_features_test" OR test_name STREQUAL "production_features_test" OR test_name STREQUAL "production_optimization_test")
    else()
        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PRIVATE litetorch Threads::Threads)
    endif()
endforeach()

if(TARGET dist_w4_fsdp_memory_test)
    target_compile_definitions(dist_w4_fsdp_memory_test PRIVATE DIST_W4_NEW)
endif()
"""


def run(cmd, cwd=None, env=None):
    print("command: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, errors="replace")
    print(r.stdout[-3000:])
    print(r.stderr[-3000:])
    print("returncode: " + str(r.returncode))
    return r


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path):
    if not os.path.isfile(path):
        return {"path": path, "exists": False, "size": None, "sha256": None}
    return {"path": path, "exists": True, "size": os.path.getsize(path), "sha256": sha256_of(path)}


def write_partial(workdir, out):
    with open(os.path.join(workdir, "partial_build_gate.json"), "w") as f:
        json.dump(out, f, indent=2)


def fail(workdir, out, message):
    out["error"] = message
    out["verdict"] = "FAIL"
    out["failing_step"] = message
    write_partial(workdir, out)
    print("BUILD_GATE_FAIL: " + message)
    return 1


def build_variant(label, pjrt, workdir, patch_path, nvcc_path):
    v = {"label": label, "pjrt": pjrt, "status": "FAIL", "failing_step": ""}
    tree = os.path.join(workdir, "tree-" + label)
    v["tree"] = tree
    if not os.path.isdir(os.path.join(tree, ".git")):
        r = run(["git", "clone", "--branch", "agent-v1", "--depth", "1", REPO, tree])
        if r.returncode != 0:
            v["failing_step"] = "agent-v1 clone failed rc=" + str(r.returncode)
            return v
    r = run(["git", "-C", tree, "rev-parse", "HEAD"])
    head = r.stdout.strip()
    if head != PIN:
        r = run(["git", "-C", tree, "fetch", "origin", PIN])
        if r.returncode != 0:
            v["failing_step"] = "fetch pin failed rc=" + str(r.returncode)
            return v
        r = run(["git", "-C", tree, "checkout", PIN])
        if r.returncode != 0:
            v["failing_step"] = "checkout pin failed rc=" + str(r.returncode)
            return v
        r = run(["git", "-C", tree, "rev-parse", "HEAD"])
        head = r.stdout.strip()
        if head != PIN:
            v["failing_step"] = "agent-v1 pin mismatch after checkout: " + head
            return v
    v["head"] = head
    r = run(["git", "-C", tree, "apply", "--check", patch_path])
    if r.returncode != 0:
        v["failing_step"] = "patch apply --check failed rc=" + str(r.returncode)
        return v
    r = run(["git", "-C", tree, "apply", patch_path])
    if r.returncode != 0:
        v["failing_step"] = "patch apply failed rc=" + str(r.returncode)
        return v
    v["patch_applied"] = True
    env = dict(os.environ)
    if pjrt:
        env["LITETORCH_TPU_PJRT"] = "1"
    r = run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=tree, env=env)
    log = r.stdout + r.stderr
    log_path = os.path.join(workdir, "build-" + label + ".log")
    with open(log_path, "w") as f:
        f.write(log)
    v["build_rc"] = r.returncode
    v["build_log"] = log_path
    lines = log.splitlines()
    nonempty = [x for x in lines if x.strip() != ""]
    v["build_ok_present"] = "[litetorch] BUILD OK" in log
    v["build_ok_last_line"] = nonempty[-1].endswith("[litetorch] BUILD OK") if nonempty else False
    v["error_lines"] = sum(1 for x in lines if "error:" in x)
    if r.returncode != 0:
        v["failing_step"] = "build_ext rc=" + str(r.returncode)
        return v
    if not v["build_ok_present"]:
        v["failing_step"] = "BUILD OK line missing from build log"
        return v
    if v["error_lines"] != 0:
        v["failing_step"] = "error: lines present: " + str(v["error_lines"])
        return v
    ext = sorted(glob.glob(os.path.join(tree, "python", "litetorch*.so")))
    v["extension_so"] = [file_record(p) for p in ext]
    if not ext:
        v["failing_step"] = "no extension .so under python/"
        return v
    buildlib_ext = sorted(glob.glob(os.path.join(tree, "build", "lib.*", "litetorch*.so")))
    v["buildlib_extension_so"] = [file_record(p) for p in buildlib_ext]
    if not buildlib_ext:
        v["failing_step"] = "no extension .so under build/lib"
        return v
    gpu = sorted(glob.glob(os.path.join(tree, "build", "lib.*", "liblitetorch_gpu.so")))
    v["gpu_lib"] = [file_record(p) for p in gpu]
    v["python_gpu_lib"] = file_record(os.path.join(tree, "python", "liblitetorch_gpu.so"))
    if gpu:
        v["gpu_lib_status"] = "present"
    elif nvcc_path is None:
        v["gpu_lib_status"] = "not_applicable"
        v["gpu_lib_reason"] = "no nvcc/CUDA on a CPU gate; liblitetorch_gpu.so is a GPU-session artifact"
    else:
        v["gpu_lib_status"] = "absent_with_nvcc_UNEXPECTED"
        v["failing_step"] = "nvcc present but liblitetorch_gpu.so not built"
        return v
    smoke_code = "\n".join([
        "import litetorch as lt",
        "print('MODE', lt.tpu.mode())",
        "print('REAL_AVAILABLE', lt.tpu.real_available())",
        "a = lt.Tensor.zeros([2, 2], lt.Device(lt.DeviceType.CPU, 0), False, lt.DataType.FP32)",
        "a.numpy()[:] = [[1.0, 2.0], [3.0, 4.0]]",
        "b = lt.Tensor.zeros([2, 2], lt.Device(lt.DeviceType.CPU, 0), False, lt.DataType.FP32)",
        "b.numpy()[:] = [[5.0, 6.0], [7.0, 8.0]]",
        "c = lt.matmul(a, b)",
        "print('MATMUL', c.cpu().numpy().tolist())",
        "assert c.cpu().numpy().tolist() == [[19.0, 22.0], [43.0, 50.0]]",
    ])
    env2 = dict(os.environ)
    env2["PYTHONPATH"] = os.path.join(tree, "python") + os.pathsep + env2.get("PYTHONPATH", "")
    r = run([sys.executable, "-c", smoke_code], env=env2)
    v["smoke_rc"] = r.returncode
    v["smoke_stdout_tail"] = r.stdout[-2000:]
    v["smoke_stderr_tail"] = r.stderr[-2000:]
    if r.returncode != 0:
        v["failing_step"] = "import smoke rc=" + str(r.returncode)
        return v
    if pjrt:
        probe_code = "\n".join([
            "import litetorch as lt",
            "print('PROBE_MODE=' + lt.tpu.mode())",
            "print('PROBE_REAL_AVAILABLE=' + str(lt.tpu.real_available()))",
        ])
        env3 = dict(env2)
        env3["LITETORCH_TPU_REAL"] = "1"
        r = run([sys.executable, "-c", probe_code], env=env3)
        v["real_probe_rc"] = r.returncode
        v["real_probe_stdout_tail"] = r.stdout[-2000:]
        v["real_probe_stderr_tail"] = r.stderr[-2000:]
        low = (r.stdout + r.stderr).lower()
        mode = None
        for line in r.stdout.splitlines():
            if line.startswith("PROBE_MODE="):
                mode = line[len("PROBE_MODE="):].strip()
        v["real_probe_mode"] = mode
        if r.returncode == 0 and mode == "real":
            v["real_probe"] = "unexpected_real"
            v["failing_step"] = "LITETORCH_TPU_REAL=1 on CPU returned mode real without libtpu"
            return v
        if r.returncode != 0 and ("libtpu" in low or "pjrt" in low or "tpu real path" in low):
            v["real_probe"] = "fail_loud_libTpu"
        elif r.returncode != 0 and ("importerror" in low or "modulenotfounderror" in low):
            v["real_probe"] = "import_broken"
            v["failing_step"] = "real-mode probe import broken rc=" + str(r.returncode)
            return v
        elif r.returncode == 0 and mode == "unavailable":
            v["real_probe"] = "unavailable_no_tpu"
        elif r.returncode == 0 and mode == "shim":
            v["real_probe"] = "silent_shim_note"
        else:
            v["real_probe"] = "other"
    v["status"] = "PASS"
    return v


def run_suite(tree_a, workdir):
    s = {"status": "FAIL", "failing_step": ""}
    harness_dir = os.path.join(workdir, "qa-cmake")
    os.makedirs(harness_dir, exist_ok=True)
    harness_path = os.path.join(harness_dir, "CMakeLists.txt")
    with open(harness_path, "w") as f:
        f.write(HARNESS_TEMPLATE.replace("__LT_ROOT__", tree_a))
    s["harness"] = harness_path
    build_dir = os.path.join(workdir, "qa-build")
    r = run(["cmake", "-S", harness_dir, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"])
    if r.returncode != 0:
        s["failing_step"] = "cmake configure rc=" + str(r.returncode)
        return s
    nproc = os.cpu_count() or 4
    r = run(["cmake", "--build", build_dir, "--parallel", str(nproc)])
    log = r.stdout + r.stderr
    s["build_rc"] = r.returncode
    s["build_error_lines"] = sum(1 for x in log.splitlines() if "error:" in x)
    if r.returncode != 0:
        s["failing_step"] = "cmake build rc=" + str(r.returncode)
        return s
    test_sources = sorted(glob.glob(os.path.join(tree_a, "tests", "*.cpp")))
    expected = 0
    for p in test_sources:
        name = os.path.splitext(os.path.basename(p))[0]
        if name not in SUITE_EXCLUDE:
            expected += 1
    s["expected_binaries"] = expected
    binaries = []
    for name in sorted(os.listdir(build_dir)):
        p = os.path.join(build_dir, name)
        if name.endswith(".so"):
            continue
        if os.path.isfile(p) and os.access(p, os.X_OK):
            binaries.append(p)
    s["built_binaries"] = len(binaries)
    s["binary_names"] = [os.path.basename(p) for p in binaries]
    if len(binaries) != expected:
        s["failing_step"] = "built binaries " + str(len(binaries)) + " != expected " + str(expected)
        return s
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = build_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    results = {}
    for p in binaries:
        name = os.path.basename(p)
        print("running suite " + name)
        r = subprocess.run([p], capture_output=True, text=True, errors="replace", env=env, cwd=workdir)
        results[name] = {"rc": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}
        print("suite " + name + " rc=" + str(r.returncode))
    s["results"] = results
    failed = [n for n, v in results.items() if v["rc"] != 0]
    s["pass_count"] = len(binaries) - len(failed)
    s["failed_binaries"] = failed
    if failed:
        s["failing_step"] = "suite binaries failed: " + ", ".join(failed)
        return s
    s["status"] = "PASS"
    return s


def run_parity(build_dir, workdir):
    p = {"status": "FAIL", "failing_step": ""}
    binary = os.path.join(build_dir, "tpu_real_matmul_test")
    if not os.path.isfile(binary):
        p["failing_step"] = "tpu_real_matmul_test binary missing from suite build"
        return p
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = build_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    print("command: " + binary)
    r = subprocess.run([binary], capture_output=True, text=True, errors="replace", env=env, cwd=workdir)
    p["rc"] = r.returncode
    p["stdout"] = r.stdout
    p["stderr_tail"] = r.stderr[-2000:]
    print(r.stdout[-3000:])
    print("returncode: " + str(r.returncode))
    if r.returncode != 0:
        p["failing_step"] = "tpu_real_matmul_test rc=" + str(r.returncode)
        return p
    if "real mode not selected; on-chip checks skipped" not in r.stdout:
        p["failing_step"] = "parity test did not take the labeled off-TPU skip path"
        return p
    if "TPU_REAL_MATMUL_TEST PASS" not in r.stdout:
        p["failing_step"] = "parity test did not print PASS"
        return p
    p["status"] = "PASS"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--inputs-clone", default="")
    ap.add_argument("--skip-variant-b", action="store_true")
    ns = ap.parse_args()
    workdir = ns.workdir
    os.makedirs(workdir, exist_ok=True)
    out = {"role": "litetorch_foundation_build_gate", "patch_sha256": PATCH_SHA256, "agent_v1_pin": PIN, "patch_verified": False, "variants": {}, "suite": {}, "parity": {}, "verdict": "not_evaluated"}
    probe = {}
    probe["python"] = sys.version
    probe["platform"] = platform.platform()
    probe["nproc"] = os.cpu_count()
    r = run(["free", "-m"])
    probe["free_m"] = r.stdout if r.returncode == 0 else "free_unavailable"
    try:
        import pybind11
        probe["pybind11"] = pybind11.__version__
    except Exception:
        probe["pybind11"] = None
        run([sys.executable, "-m", "pip", "install", "pybind11"])
        try:
            import pybind11
            probe["pybind11"] = pybind11.__version__
        except Exception:
            probe["pybind11"] = None
    if probe["pybind11"] is None:
        return fail(workdir, out, "pybind11 unavailable and pip install failed")
    cmake_path = shutil.which("cmake")
    if cmake_path is None:
        run([sys.executable, "-m", "pip", "install", "cmake"])
        local_cmake = os.path.join(os.path.expanduser("~"), ".local", "bin", "cmake")
        if os.path.isfile(local_cmake):
            os.environ["PATH"] = os.path.dirname(local_cmake) + os.pathsep + os.environ.get("PATH", "")
            cmake_path = local_cmake
        else:
            cmake_path = shutil.which("cmake")
    probe["cmake"] = cmake_path
    if cmake_path is None:
        return fail(workdir, out, "cmake unavailable and pip install failed")
    probe["nvcc"] = shutil.which("nvcc")
    probe["git"] = shutil.which("git")
    out["probe"] = probe
    if ns.inputs_clone and os.path.isdir(os.path.join(ns.inputs_clone, "tpu-real-foundation")):
        clone_dir = ns.inputs_clone
        probe["inputs_clone"] = "provided"
    else:
        clone_dir = os.path.join(workdir, "kaggle-run-inputs-clone")
        if os.path.isdir(os.path.join(clone_dir, "tpu-real-foundation")):
            probe["inputs_clone"] = "reused"
        else:
            r = run(["git", "clone", "--depth", "1", "--branch", "kaggle-run-inputs", REPO, clone_dir])
            if r.returncode != 0:
                return fail(workdir, out, "kaggle-run-inputs clone failed rc=" + str(r.returncode))
            probe["inputs_clone"] = "cloned"
    out["inputs_clone"] = clone_dir
    patch_src = os.path.join(clone_dir, PATCH_REPO_PATH)
    if not os.path.isfile(patch_src):
        return fail(workdir, out, "patch file missing in inputs clone: " + PATCH_REPO_PATH)
    got = sha256_of(patch_src)
    if got != PATCH_SHA256:
        return fail(workdir, out, "patch sha256 mismatch: got " + got + " expected " + PATCH_SHA256)
    patch_path = os.path.join(workdir, "P-BACKEND-tpu-real-foundation.patch")
    shutil.copyfile(patch_src, patch_path)
    out["patch_verified"] = True
    out["patch_path"] = patch_path
    print("patch verified " + PATCH_SHA256)
    va = build_variant("a", False, workdir, patch_path, probe["nvcc"])
    out["variants"]["a"] = va
    if va["status"] == "PASS":
        if ns.skip_variant_b:
            out["variants"]["b"] = {"label": "b", "pjrt": True, "attempted": False, "status": "not_evaluated", "reason": "skipped by --skip-variant-b"}
        else:
            vb = build_variant("b", True, workdir, patch_path, probe["nvcc"])
            out["variants"]["b"] = vb
        s = run_suite(os.path.join(workdir, "tree-a"), workdir)
        out["suite"] = s
        if s["status"] == "PASS":
            p = run_parity(os.path.join(workdir, "qa-build"), workdir)
            out["parity"] = p
        else:
            out["parity"] = {"status": "not_evaluated", "reason": "suite did not pass"}
    else:
        out["variants"]["b"] = {"label": "b", "pjrt": True, "attempted": False, "status": "not_evaluated", "reason": "variant A build failed"}
        out["suite"] = {"status": "not_evaluated", "reason": "variant A build failed"}
        out["parity"] = {"status": "not_evaluated", "reason": "variant A build failed"}
    if va["status"] != "PASS":
        out["verdict"] = "FAIL"
        out["failing_step"] = va.get("failing_step", "variant A failed")
    elif out["variants"]["b"].get("status") == "FAIL":
        out["verdict"] = "FAIL"
        out["failing_step"] = out["variants"]["b"].get("failing_step", "variant B failed")
    elif out["suite"].get("status") != "PASS":
        out["verdict"] = "FAIL"
        out["failing_step"] = out["suite"].get("failing_step", "suite failed")
    elif out["parity"].get("status") != "PASS":
        out["verdict"] = "FAIL"
        out["failing_step"] = out["parity"].get("failing_step", "parity test failed")
    elif out["variants"]["b"].get("status") == "not_evaluated":
        out["verdict"] = "not_evaluated"
        out["failing_step"] = "variant B not evaluated: " + out["variants"]["b"].get("reason", "")
    else:
        out["verdict"] = "PASS"
    write_partial(workdir, out)
    print(json.dumps(out, indent=2)[:4000])
    print("partial_build_gate.json written verdict=" + out["verdict"])
    if out["verdict"] == "PASS":
        return 0
    if out["verdict"] == "FAIL":
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
