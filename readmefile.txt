sequantial   |       parallel                         |  distributed 
0.15 seconds.    Workers | Time (s) | Speedup
                -------- | -------- | -------              Node 1 processed 47 images in 0.08s
                1        | 0.38     | 1.00x                Node 2 processed 47 images in 0.08s 
                2        | 0.39     | 0.97x                Total distributed time: 0.41s
                4        | 0.42     | 0.90x
                8        | 0.55     | 0.69x

Even though parallel processing is expected to speed up execution, in this experiment the best time occurred with 1 worker (sequential).
This is because the dataset was small (only a few dozen images), so the overhead of process creation, data transfer, and I/O synchronization became larger than the computation time itself.
In larger datasets, parallelism would show clear benefits.




Parallelism theoretically improves performance by using multiple CPU cores, but in practice:

Small workloads are dominated by overhead (process start-up and inter-process communication).

I/O-bound operations (like image read/write) limit scalability.

Python’s multiprocessing still incurs serialization (pickling) cost when transferring image data between processes.

The Global Interpreter Lock (GIL) also limits efficiency for some operations.

For larger image sets or CPU-heavy tasks (e.g., applying multiple filters or deep learning preprocessing), parallelism and distributed approaches would yield noticeable performance improvements.