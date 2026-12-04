# PDC Mini-Project: Parallel Numerical Integration (pi)

All code from the report screenshots (Figure 1 to 21), in the same order. Each file has its compile and run commands below it. Comments in the code are in English.

Folder: `~/pdc_project`

---

## Step 0: Setup (Figure 1)

```bash
sudo apt install -y g++ openmpi-bin libopenmpi-dev python3-matplotlib
mkdir -p ~/pdc_project && cd ~/pdc_project
nproc            # number of CPUs (4 on our machine)
g++ --version    # compiler version (11.4.0)
```

Note: in the report, `python3-matplotlib` was not found at first because `apt update` had not been run. If you get the same error, run this first:

```bash
sudo apt update
```

---

## Step 1: sequential.cpp (Figure 2 and 3)

To create the file: `nano sequential.cpp`, paste the code, then `Ctrl+O`, `Enter`, `Ctrl+X`.

```cpp
#include <iostream>   // cout, cerr (printing)
#include <iomanip>    // fixed, setprecision (number formatting)
#include <chrono>     // timer
#include <cmath>      // fabs, M_PI
#include <cstdlib>    // atoll (string to number)
using namespace std;

// The function we integrate: f(x) = 4 / (1 + x^2)
// Its area from 0 to 1 is exactly pi.
double f(double x) { return 4.0 / (1.0 + x * x); }

int main(int argc, char* argv[]) {
    // n = number of rectangles, taken from the command line (default 100 million)
    long long n = (argc > 1) ? atoll(argv[1]) : 100000000LL;

    // Input check: n must be positive
    if (n <= 0) { cerr << "Error: n must be positive\n"; return 1; }

    double a = 0.0, b = 1.0;   // integration interval [a, b]
    double h = (b - a) / n;    // width of each rectangle
    double sum = 0.0;          // running total of the heights

    // Start the timer (only the loop is timed)
    auto t1 = chrono::high_resolution_clock::now();

    // One thread visits every rectangle, one by one
    for (long long i = 0; i < n; i++) {
        double x = a + (i + 0.5) * h;   // midpoint of i-th rectangle
        sum += f(x);                    // add the height at the midpoint
    }

    // Total area = sum of heights * width
    double result = sum * h;

    // Stop the timer
    auto t2 = chrono::high_resolution_clock::now();

    double time = chrono::duration<double>(t2 - t1).count();  // elapsed seconds
    double error = fabs(result - M_PI);                        // distance from real pi

    // Human-readable output (12 digits after the decimal point)
    cout << fixed << setprecision(12);
    cout << "Sequential | n = " << n << "\nPi approx = " << result
         << "\nError     = " << error << "\nTime      = " << time << " s\n";

    // Machine-readable line: benchmark.sh picks it up with grep and saves it in results.csv
    // Format: RESULT,type,n,workers,pi,error,time   (workers = 1 for sequential)
    cout << "RESULT,seq," << n << ",1," << result << "," << error << "," << time << "\n";
    return 0;
}
```

Compile and run (Figure 4 and 5):

```bash
g++ -O2 -o sequential sequential.cpp
./sequential 100000000
```

---

## Step 2: parallel_omp.cpp (Figure 6 and 7)

To create the file: `nano parallel_omp.cpp`

```cpp
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <omp.h>      // OpenMP library
using namespace std;

// Same function as the sequential version
double f(double x) { return 4.0 / (1.0 + x * x); }

int main(int argc, char* argv[]) {
    // Three inputs from the command line:
    //   argv[1] = n (rectangles), argv[2] = threads, argv[3] = mode
    long long n = (argc > 1) ? atoll(argv[1]) : 100000000LL;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    int mode    = (argc > 3) ? atoi(argv[3]) : 0;   // 0 = reduction, 1 = atomic

    // Input check
    if (n <= 0 || threads <= 0) { cerr << "Error: invalid input\n"; return 1; }

    omp_set_num_threads(threads);   // tell OpenMP how many threads to use

    double a = 0.0, b = 1.0;
    double h = (b - a) / n;         // width of each rectangle
    double sum = 0.0;               // shared total

    double t1 = omp_get_wtime();    // start the timer

    if (mode == 0) {
        // MODE 0: reduction
        // The loop iterations are split between the threads.
        // Each thread keeps its own private copy of sum, and OpenMP adds
        // all the private copies together at the end (no race condition, no locks).
        #pragma omp parallel for reduction(+:sum)
        for (long long i = 0; i < n; i++) {
            sum += f(a + (i + 0.5) * h);
        }
    } else {
        // MODE 1: atomic
        // All threads add into the same shared sum.
        // "atomic" lets only one thread do the update at a time, so the answer
        // is correct, but threads must wait for each other, so it is slower.
        #pragma omp parallel for
        for (long long i = 0; i < n; i++) {
            double v = f(a + (i + 0.5) * h);   // computed in parallel
            #pragma omp atomic
            sum += v;                          // one thread at a time
        }
    }

    double result = sum * h;                // total area = pi
    double time = omp_get_wtime() - t1;     // elapsed seconds
    double error = fabs(result - M_PI);     // distance from real pi

    // Human-readable output
    cout << fixed << setprecision(12);
    cout << "OpenMP (" << (mode == 0 ? "reduction" : "atomic") << ") | threads = "
         << threads << " | n = " << n << "\nPi approx = " << result
         << "\nError     = " << error << "\nTime      = " << time << " s\n";

    // Machine-readable line for benchmark.sh
    // tag is "omp" for reduction mode and "omp_atomic" for atomic mode
    cout << "RESULT," << (mode == 0 ? "omp" : "omp_atomic") << "," << n << ","
         << threads << "," << result << "," << error << "," << time << "\n";
    return 0;
}
```

Compile and run (Figure 8):

```bash
g++ -O2 -fopenmp -o parallel_omp parallel_omp.cpp
./parallel_omp 100000000 1
./parallel_omp 100000000 2
./parallel_omp 100000000 4
```

To run the atomic mode (last number = 1):

```bash
./parallel_omp 100000000 4 1
```

---

## Step 3: mpi_integration.cpp (Figure 9 and 10)

To create the file: `nano mpi_integration.cpp`

```cpp
#include <mpi.h>      // MPI library
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
using namespace std;

// Same function as the other versions
double f(double x) { return 4.0 / (1.0 + x * x); }

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);                    // start MPI (all processes begin here)

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);      // my process number (0, 1, 2, ...)
    MPI_Comm_size(MPI_COMM_WORLD, &size);      // total number of processes

    // Only rank 0 (the coordinator) reads n from the command line
    long long n = 0;
    if (rank == 0) n = (argc > 1) ? atoll(argv[1]) : 100000000LL;

    // Rank 0 sends n to everyone (broadcast)
    MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // Input check: if n is invalid, stop all processes
    if (n <= 0) {
        if (rank == 0) cerr << "Error: n must be positive\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double a = 0.0, b = 1.0, h = (b - a) / n;   // interval and rectangle width

    // Block decomposition: divide the n rectangles between the processes.
    // base = rectangles every process gets at least,
    // rem  = leftover rectangles (given one each to the first "rem" ranks,
    //        so no rectangle is lost when n is not divisible by size).
    long long base = n / size, rem = n % size;
    long long start = rank * base + (rank < rem ? rank : rem);   // my first rectangle
    long long count = base + (rank < rem ? 1 : 0);               // how many I get
    long long end = start + count;                               // my range is [start, end)

    MPI_Barrier(MPI_COMM_WORLD);   // wait until all processes are ready, so timing starts together
    double t1 = MPI_Wtime();       // start the timer

    // Each process computes only its own part of the sum
    double local = 0.0;
    for (long long i = start; i < end; i++) {
        local += f(a + (i + 0.5) * h);
    }
    local *= h;   // my partial area

    // Each process reports which range it handled and its partial result
    cout << "Process " << rank << "/" << size << " -> rectangles [" << start
         << ", " << end << ") partial = " << fixed << setprecision(12) << local << endl;

    // Collect all partial results on rank 0 (sum of all partial areas = pi)
    double global = 0.0;
    MPI_Reduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // The whole job is as slow as the slowest process,
    // so take the MAXIMUM time over all processes as the final time
    double mytime = MPI_Wtime() - t1, maxtime = 0.0;
    MPI_Reduce(&mytime, &maxtime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Only rank 0 prints the final result (otherwise every process would print it)
    if (rank == 0) {
        double error = fabs(global - M_PI);
        cout << "MPI | processes = " << size << " | n = " << n
             << "\nPi approx = " << global << "\nError     = " << error
             << "\nTime      = " << maxtime << " s\n";

        // Machine-readable line for benchmark.sh
        cout << "RESULT,mpi," << n << "," << size << "," << global << ","
             << error << "," << maxtime << "\n";
    }

    MPI_Finalize();   // shut down MPI
    return 0;
}
```

Compile and run (Figure 11):

```bash
mpic++ -O2 -o mpi_integration mpi_integration.cpp
mpirun --oversubscribe -np 4 ./mpi_integration 100000000
```

---

## Step 4: benchmark.sh (Figure 12 and 13)

To create the file: `nano benchmark.sh`

```bash
#!/bin/bash
# Runs every program for every input size and saves all RESULT lines in results.csv

# Create results.csv and write the column names (">" overwrites the old file)
echo "tag,type,n,workers,pi,error,time" > results.csv

# Three input sizes: 10 million, 100 million, 1 billion rectangles
for n in 10000000 100000000 1000000000; do

  # Sequential run (baseline).
  # grep ^RESULT keeps only lines starting with RESULT; ">>" appends to the file
  ./sequential $n | grep ^RESULT >> results.csv

  # OpenMP with 1, 2, 4 and 8 threads (mode 0 = reduction)
  for t in 1 2 4 8; do
    ./parallel_omp $n $t 0 | grep ^RESULT >> results.csv
  done

  # MPI with 1, 2, 4 and 8 processes
  # --oversubscribe allows 8 processes even though the machine has only 4 CPUs
  for p in 1 2 4 8; do
    mpirun --oversubscribe -np $p ./mpi_integration $n | grep ^RESULT >> results.csv
  done
done

echo "Done. See results.csv"
```

To run it (all three programs must be compiled first, otherwise you get "./sequential: No such file or directory", see Figure 13):

```bash
chmod +x benchmark.sh
./benchmark.sh
cat results.csv
```

To check that the sequential rows are present (Figure 17):

```bash
grep seq results.csv
```

---

## Step 5: analyze.py (Figure 14 and 15)

To create the file: `nano analyze.py`

```python
import csv
import matplotlib
matplotlib.use("Agg")                 # draw graphs into files, not on screen
import matplotlib.pyplot as plt

# Read every row of results.csv
rows = list(csv.DictReader(open("results.csv")))

# Baseline: sequential time for each input size  ->  {n: time}
# (If there are no "seq" rows, this dictionary is empty and the code below
#  fails with KeyError, see Figure 16)
seq = {r["n"]: float(r["time"]) for r in rows if r["type"] == "seq"}

# Print the table header
print(f"{'Type':5} {'n':>12} {'Workers':>8} {'Seq(s)':>9} {'Par(s)':>9} {'Speedup':>8} {'Eff':>7}")

data = {}   # stores the numbers needed for the graphs
for r in rows:
    if r["type"] in ("omp", "mpi"):
        n, w, t = r["n"], int(r["workers"]), float(r["time"])
        sp = seq[n] / t        # speedup = sequential time / parallel time
        ef = sp / w            # efficiency = speedup / number of workers
        data.setdefault((r["type"], n), []).append((w, t, sp))
        print(f"{r['type']:5} {n:>12} {w:>8} {seq[n]:>9.4f} {t:>9.4f} {sp:>8.2f} {ef:>7.2f}")

# Graph 1: Speedup vs Workers
plt.figure(figsize=(7, 5))
for (typ, n), pts in data.items():
    style = "-o" if typ == "omp" else "--s"      # OpenMP: solid line, MPI: dashed line
    plt.plot([p[0] for p in pts], [p[2] for p in pts], style, label=f"{typ.upper()} n={n}")
mx = max(p[0] for pts in data.values() for p in pts)   # largest number of workers
plt.plot([1, mx], [1, mx], "k:", label="Ideal")        # ideal speedup line (black dotted)
plt.xlabel("Workers"); plt.ylabel("Speedup"); plt.title("Speedup vs Workers")
plt.legend(fontsize=7); plt.grid(True); plt.savefig("graph_speedup.png", dpi=150)

# Graph 2: Execution time vs Workers
plt.figure(figsize=(7, 5))
for (typ, n), pts in data.items():
    style = "-o" if typ == "omp" else "--s"
    plt.plot([p[0] for p in pts], [p[1] for p in pts], style, label=f"{typ.upper()} n={n}")
plt.yscale("log")    # log scale, because the times differ a lot (0.007 s to 2.5 s)
plt.xlabel("Workers"); plt.ylabel("Time (s, log scale)"); plt.title("Execution Time vs Workers")
plt.legend(fontsize=7); plt.grid(True); plt.savefig("graph_time.png", dpi=150)

print("Saved graph_speedup.png and graph_time.png")
```

To run it (Figure 20 and 21). The table is also saved in `table.txt`:

```bash
python3 analyze.py | tee table.txt
```

If you get `KeyError: '10000000'` (Figure 16), `results.csv` has no sequential rows. Compile `sequential` and run `./benchmark.sh` again.

---

## Full order at a glance

```bash
cd ~/pdc_project

# compile
g++ -O2 -o sequential sequential.cpp
g++ -O2 -fopenmp -o parallel_omp parallel_omp.cpp
mpic++ -O2 -o mpi_integration mpi_integration.cpp

# run each program once
./sequential 100000000
./parallel_omp 100000000 4
mpirun --oversubscribe -np 4 ./mpi_integration 100000000

# full benchmark and analysis
chmod +x benchmark.sh
./benchmark.sh
python3 analyze.py | tee table.txt
ls
```
