#include <iostream>
#include <cmath>
#include <mpi.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>

#define BLOCK_X 8
#define BLOCK_Y 8
#define BLOCK_Z 8

#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

struct Grid {
    int N;
    double Lx, Ly, Lz;
    double hx, hy, hz;
};

__device__ inline size_t idx(int i, int j, int k, int Ny_size, int Nz_size) {
    return (static_cast<size_t>(i) * Ny_size + static_cast<size_t>(j)) * Nz_size
           + static_cast<size_t>(k);
}

__device__ double u_analytical_device(double x, double y, double z, double t,
                                       double Lx, double Ly, double Lz, double omega) {
    return sin(M_PI * x / Lx) * sin(M_PI * y / Ly) * sin(2.0 * M_PI * z / Lz)
           * cos(omega * t + 2.0 * M_PI);
}

__global__ void initialize_kernel(double* phi, Grid g, int i_start, int j_start, int k_start,
                                   int Nx_loc, int Ny_loc, int Nz_loc,
                                   double omega, int Ny_sz, int Nz_sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i <= Nx_loc + 1 && j <= Ny_loc + 1 && k <= Nz_loc + 1) {
        int i_glob = i_start + i - 1;
        int j_glob = j_start + j - 1;
        int k_glob = k_start + k - 1;

        if (k_glob < 0) k_glob += g.N;
        if (k_glob > g.N) k_glob -= g.N;

        double x = i_glob * g.hx;
        double y = j_glob * g.hy;
        double z = k_glob * g.hz;

        phi[idx(i, j, k, Ny_sz, Nz_sz)] =
            u_analytical_device(x, y, z, 0.0, g.Lx, g.Ly, g.Lz, omega);
    }
}

__global__ void pack_x_boundary(const double* u, double* buffer, int i_plane,
                                 int Ny_sz, int Nz_sz, int buffer_offset) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (j < Ny_sz && k < Nz_sz) {
        buffer[buffer_offset + j * Nz_sz + k] = u[idx(i_plane, j, k, Ny_sz, Nz_sz)];
    }
}

__global__ void unpack_x_boundary(double* u, const double* buffer, int i_plane,
                                   int Ny_sz, int Nz_sz, int buffer_offset) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (j < Ny_sz && k < Nz_sz) {
        u[idx(i_plane, j, k, Ny_sz, Nz_sz)] = buffer[buffer_offset + j * Nz_sz + k];
    }
}

__global__ void pack_y_boundary(const double* u, double* buffer, int j_plane,
                                 int Nx_sz, int Ny_sz, int Nz_sz, int buffer_offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < Nx_sz && k < Nz_sz) {
        buffer[buffer_offset + i * Nz_sz + k] = u[idx(i, j_plane, k, Ny_sz, Nz_sz)];
    }
}

__global__ void unpack_y_boundary(double* u, const double* buffer, int j_plane,
                                   int Nx_sz, int Ny_sz, int Nz_sz, int buffer_offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < Nx_sz && k < Nz_sz) {
        u[idx(i, j_plane, k, Ny_sz, Nz_sz)] = buffer[buffer_offset + i * Nz_sz + k];
    }
}

__global__ void apply_bc_kernel(double* u, int px, int py, int Px, int Py,
                                 int Nx_loc, int Ny_loc, int Nz_loc,
                                 int Ny_sz, int Nz_sz) {
    int idx_thread = blockIdx.x * blockDim.x + threadIdx.x;

    // X boundaries (varying j, k)
    int total_yz = (Ny_loc + 3) * (Nz_loc + 3);
    if (idx_thread < total_yz) {
        int j = idx_thread / (Nz_loc + 3);
        int k = idx_thread % (Nz_loc + 3);

        if (px == 0) {
            u[idx(0, j, k, Ny_sz, Nz_sz)] = 0.0;
        }
        if (px == Px - 1) {
            u[idx(Nx_loc + 1, j, k, Ny_sz, Nz_sz)] = 0.0;
        }
    }

    // Y boundaries (varying i, k)
    int total_xz = (Nx_loc + 3) * (Nz_loc + 3);
    if (idx_thread < total_xz) {
        int i = idx_thread / (Nz_loc + 3);
        int k = idx_thread % (Nz_loc + 3);

        if (py == 0) {
            u[idx(i, 0, k, Ny_sz, Nz_sz)] = 0.0;
        }
        if (py == Py - 1) {
            u[idx(i, Ny_loc + 1, k, Ny_sz, Nz_sz)] = 0.0;
        }
    }
}

__global__ void laplacian_kernel(const double* u, double* laplacian,
                                  Grid g, int Nx_loc, int Ny_loc, int Nz_loc,
                                  int i_min, int i_max, int j_min, int j_max,
                                  int Ny_sz, int Nz_sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + i_min;
    int j = blockIdx.y * blockDim.y + threadIdx.y + j_min;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (i <= i_max && j <= j_max && k <= Nz_loc) {
        int km = (k == 1) ? Nz_loc : (k - 1);
        int kp = (k == Nz_loc) ? 1 : (k + 1);

        double u_center = u[idx(i, j, k, Ny_sz, Nz_sz)];
        double ux = (u[idx(i-1, j, k, Ny_sz, Nz_sz)]
                     - 2.0 * u_center
                     + u[idx(i+1, j, k, Ny_sz, Nz_sz)]) / (g.hx * g.hx);
        double uy = (u[idx(i, j-1, k, Ny_sz, Nz_sz)]
                     - 2.0 * u_center
                     + u[idx(i, j+1, k, Ny_sz, Nz_sz)]) / (g.hy * g.hy);
        double uz = (u[idx(i, j, km, Ny_sz, Nz_sz)]
                     - 2.0 * u_center
                     + u[idx(i, j, kp, Ny_sz, Nz_sz)]) / (g.hz * g.hz);

        laplacian[idx(i, j, k, Ny_sz, Nz_sz)] = ux + uy + uz;
    }
}

__global__ void first_step_kernel(const double* u_curr, const double* laplacian,
                                   double* u_next, double coeff,
                                   int i_min, int i_max, int j_min, int j_max,
                                   int Nz_loc, int Ny_sz, int Nz_sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + i_min;
    int j = blockIdx.y * blockDim.y + threadIdx.y + j_min;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (i <= i_max && j <= j_max && k <= Nz_loc) {
        size_t index = idx(i, j, k, Ny_sz, Nz_sz);
        u_next[index] = u_curr[index] + coeff * laplacian[index];
    }
}

__global__ void time_step_kernel(const double* u_curr, const double* u_prev,
                                  const double* laplacian, double* u_next,
                                  double coeff, int i_min, int i_max,
                                  int j_min, int j_max, int Nz_loc,
                                  int Ny_sz, int Nz_sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + i_min;
    int j = blockIdx.y * blockDim.y + threadIdx.y + j_min;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (i <= i_max && j <= j_max && k <= Nz_loc) {
        size_t index = idx(i, j, k, Ny_sz, Nz_sz);
        u_next[index] = 2.0 * u_curr[index] - u_prev[index] + coeff * laplacian[index];
    }
}

__global__ void error_kernel(const double* u, double* errors,
                              Grid g, int i_start, int j_start, int k_start,
                              int Nx_loc, int Ny_loc, int Nz_loc,
                              double tfin, double omega, int Ny_sz, int Nz_sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (i <= Nx_loc && j <= Ny_loc && k <= Nz_loc) {
        int i_glob = i_start + i - 1;
        int j_glob = j_start + j - 1;
        int k_glob = k_start + k - 1;

        double x = i_glob * g.hx;
        double y = j_glob * g.hy;
        double z = k_glob * g.hz;

        double ua = u_analytical_device(x, y, z, tfin, g.Lx, g.Ly, g.Lz, omega);
        double err = fabs(u[idx(i, j, k, Ny_sz, Nz_sz)] - ua);

        size_t tid = (i - 1) * Ny_loc * Nz_loc + (j - 1) * Nz_loc + (k - 1);
        errors[tid] = err;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int local_rank = rank % 4;
    CUDA_CHECK(cudaSetDevice(local_rank));

    if (argc < 7) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " N K Lx Ly Lz tau\n";
        }
        MPI_Finalize();
        return 1;
    }

    int N = std::stoi(argv[1]);
    int Ksteps = std::stoi(argv[2]);
    double Lx = std::stod(argv[3]);
    double Ly = std::stod(argv[4]);
    double Lz = std::stod(argv[5]);
    double tau = std::stod(argv[6]);

    Grid g{N, Lx, Ly, Lz, Lx / N, Ly / N, Lz / N};

    const double a2 = 1.0 / (M_PI * M_PI);
    const double omega = std::sqrt(1.0/(Lx*Lx) + 1.0/(Ly*Ly) + 4.0/(Lz*Lz));

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(nprocs, 3, dims);
    int Px = dims[0], Py = dims[1], Pz = dims[2];

    MPI_Comm cart_comm;
    int periods[3] = {0, 0, 1};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart_comm);

    int coords[3];
    MPI_Cart_coords(cart_comm, rank, 3, coords);
    int px = coords[0], py = coords[1], pz = coords[2];

    int left_x, right_x, left_y, right_y, left_z, right_z;
    MPI_Cart_shift(cart_comm, 0, 1, &left_x, &right_x);
    MPI_Cart_shift(cart_comm, 1, 1, &left_y, &right_y);
    MPI_Cart_shift(cart_comm, 2, 1, &left_z, &right_z);

    int base_nx = N / Px, base_ny = N / Py, base_nz = N / Pz;
    int extra_nx = N % Px, extra_ny = N % Py, extra_nz = N % Pz;

    int Nx_loc = base_nx + (px < extra_nx ? 1 : 0);
    int Ny_loc = base_ny + (py < extra_ny ? 1 : 0);
    int Nz_loc = base_nz + (pz < extra_nz ? 1 : 0);

    int i_start = px * base_nx + std::min(px, extra_nx);
    int j_start = py * base_ny + std::min(py, extra_ny);
    int k_start = pz * base_nz + std::min(pz, extra_nz);

    int Ny_sz = Ny_loc + 3;
    int Nz_sz = Nz_loc + 3;
    size_t local_size = static_cast<size_t>(Nx_loc + 3) * Ny_sz * Nz_sz;

    double t_total0 = MPI_Wtime();
    double t_init0 = MPI_Wtime();
    double t_malloc = 0.0, t_memset = 0.0;
    double t_init_kernel = 0.0, t_init_bc = 0.0;
    double t_init_laplacian = 0.0, t_init_first_step = 0.0;

    double t0 = MPI_Wtime();
    double *d_u_prev, *d_u_curr, *d_u_next, *d_laplacian;
    CUDA_CHECK(cudaMalloc(&d_u_prev, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_u_curr, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_u_next, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_laplacian, local_size * sizeof(double)));

    // Allocate device buffers for halo exchange
    double *d_send_buf, *d_recv_buf;
    size_t max_buf_size = std::max(Ny_sz * Nz_sz, (Nx_loc + 3) * Nz_sz);
    CUDA_CHECK(cudaMalloc(&d_send_buf, max_buf_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_recv_buf, max_buf_size * sizeof(double)));

    t_malloc = MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    CUDA_CHECK(cudaMemset(d_u_prev, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaDeviceSynchronize());
    t_memset = MPI_Wtime() - t0;

    dim3 blockDim_init(8, 8, 8);
    dim3 gridDim_init((Nx_loc + 3 + 7) / 8, (Ny_loc + 3 + 7) / 8, (Nz_loc + 3 + 7) / 8);

    t0 = MPI_Wtime();
    initialize_kernel<<<gridDim_init, blockDim_init>>>(
        d_u_curr, g, i_start, j_start, k_start,
        Nx_loc, Ny_loc, Nz_loc, omega, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    t_init_kernel = MPI_Wtime() - t0;

    int bc_threads = 256;
    int max_bc_size = std::max((Ny_loc + 3) * (Nz_loc + 3), 
                                (Nx_loc + 3) * (Nz_loc + 3));
    int bc_blocks = (max_bc_size + bc_threads - 1) / bc_threads;

    t0 = MPI_Wtime();
    apply_bc_kernel<<<bc_blocks, bc_threads>>>(
        d_u_curr, px, py, Px, Py, Nx_loc, Ny_loc, Nz_loc, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    t_init_bc = MPI_Wtime() - t0;

    int i_min = (px == 0) ? 2 : 1;
    int i_max = (px == Px-1) ? Nx_loc : (Nx_loc + 1);
    int j_min = (py == 0) ? 2 : 1;
    int j_max = (py == Py-1) ? Ny_loc : (Ny_loc + 1);

    dim3 blockDim(BLOCK_X, BLOCK_Y, BLOCK_Z);
    dim3 gridDim((i_max - i_min + 1 + BLOCK_X - 1) / BLOCK_X,
                 (j_max - j_min + 1 + BLOCK_Y - 1) / BLOCK_Y,
                 (Nz_loc + BLOCK_Z - 1) / BLOCK_Z);

    t0 = MPI_Wtime();
    laplacian_kernel<<<gridDim, blockDim>>>(
        d_u_curr, d_laplacian, g, Nx_loc, Ny_loc, Nz_loc,
        i_min, i_max, j_min, j_max, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    t_init_laplacian = MPI_Wtime() - t0;

    double coeff_first = 0.5 * a2 * tau * tau;

    t0 = MPI_Wtime();
    first_step_kernel<<<gridDim, blockDim>>>(
        d_u_curr, d_laplacian, d_u_next, coeff_first,
        i_min, i_max, j_min, j_max, Nz_loc, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());

    apply_bc_kernel<<<bc_blocks, bc_threads>>>(
        d_u_next, px, py, Px, Py, Nx_loc, Ny_loc, Nz_loc, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    t_init_first_step = MPI_Wtime() - t0;

    std::swap(d_u_prev, d_u_curr);
    std::swap(d_u_curr, d_u_next);

    double t_init1 = MPI_Wtime();
    double t_step0 = MPI_Wtime();

    std::vector<double> h_send_buf(max_buf_size);
    std::vector<double> h_recv_buf(max_buf_size);

    double coeff = a2 * tau * tau;
    double t_mpi_comm = 0.0, t_h2d = 0.0, t_d2h = 0.0;
    double t_kernel_laplacian = 0.0, t_kernel_timestep = 0.0, t_kernel_bc = 0.0;

    dim3 pack_block(16, 16);
    dim3 pack_grid_x((Ny_sz + 15) / 16, (Nz_sz + 15) / 16);
    dim3 pack_grid_y((Nx_loc + 3 + 15) / 16, (Nz_sz + 15) / 16);

    for (int n = 1; n < Ksteps; ++n) {
        double t_comm0 = MPI_Wtime();

        // X-direction halo exchange
        if (left_x >= 0 || right_x >= 0) {
            double t_d2h0 = MPI_Wtime();

            // Pack and copy to host
            if (right_x >= 0) {
                pack_x_boundary<<<pack_grid_x, pack_block>>>(d_u_curr, d_send_buf, Nx_loc, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_send_buf.data(), d_send_buf, Ny_sz * Nz_sz * sizeof(double),
                                     cudaMemcpyDeviceToHost));
                MPI_Sendrecv(h_send_buf.data(), Ny_sz * Nz_sz, MPI_DOUBLE, right_x, 0,
                            h_recv_buf.data(), Ny_sz * Nz_sz, MPI_DOUBLE, right_x, 0,
                            cart_comm, MPI_STATUS_IGNORE);
            }
            if (left_x >= 0) {
                pack_x_boundary<<<pack_grid_x, pack_block>>>(d_u_curr, d_send_buf, 1, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_send_buf.data(), d_send_buf, Ny_sz * Nz_sz * sizeof(double),
                                     cudaMemcpyDeviceToHost));
                MPI_Sendrecv(h_send_buf.data(), Ny_sz * Nz_sz, MPI_DOUBLE, left_x, 1,
                            h_recv_buf.data(), Ny_sz * Nz_sz, MPI_DOUBLE, left_x, 1,
                            cart_comm, MPI_STATUS_IGNORE);
            }
            t_d2h += MPI_Wtime() - t_d2h0;

            double t_h2d0 = MPI_Wtime();
            // Copy from host and unpack
            if (right_x >= 0) {
                CUDA_CHECK(cudaMemcpy(d_recv_buf, h_recv_buf.data(), Ny_sz * Nz_sz * sizeof(double),
                                     cudaMemcpyHostToDevice));
                unpack_x_boundary<<<pack_grid_x, pack_block>>>(d_u_curr, d_recv_buf, Nx_loc + 1, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
            }
            if (left_x >= 0) {
                CUDA_CHECK(cudaMemcpy(d_recv_buf, h_recv_buf.data(), Ny_sz * Nz_sz * sizeof(double),
                                     cudaMemcpyHostToDevice));
                unpack_x_boundary<<<pack_grid_x, pack_block>>>(d_u_curr, d_recv_buf, 0, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            t_h2d += MPI_Wtime() - t_h2d0;
        }

        // Y-direction halo exchange
        if (left_y >= 0 || right_y >= 0) {
            double t_d2h0 = MPI_Wtime();

            if (right_y >= 0) {
                pack_y_boundary<<<pack_grid_y, pack_block>>>(d_u_curr, d_send_buf, Ny_loc, 
                                                             Nx_loc + 3, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_send_buf.data(), d_send_buf, (Nx_loc + 3) * Nz_sz * sizeof(double),
                                     cudaMemcpyDeviceToHost));
                MPI_Sendrecv(h_send_buf.data(), (Nx_loc + 3) * Nz_sz, MPI_DOUBLE, right_y, 2,
                            h_recv_buf.data(), (Nx_loc + 3) * Nz_sz, MPI_DOUBLE, right_y, 2,
                            cart_comm, MPI_STATUS_IGNORE);
            }
            if (left_y >= 0) {
                pack_y_boundary<<<pack_grid_y, pack_block>>>(d_u_curr, d_send_buf, 1,
                                                             Nx_loc + 3, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_send_buf.data(), d_send_buf, (Nx_loc + 3) * Nz_sz * sizeof(double),
                                     cudaMemcpyDeviceToHost));
                MPI_Sendrecv(h_send_buf.data(), (Nx_loc + 3) * Nz_sz, MPI_DOUBLE, left_y, 3,
                            h_recv_buf.data(), (Nx_loc + 3) * Nz_sz, MPI_DOUBLE, left_y, 3,
                            cart_comm, MPI_STATUS_IGNORE);
            }
            t_d2h += MPI_Wtime() - t_d2h0;

            double t_h2d0 = MPI_Wtime();
            if (right_y >= 0) {
                CUDA_CHECK(cudaMemcpy(d_recv_buf, h_recv_buf.data(), (Nx_loc + 3) * Nz_sz * sizeof(double),
                                     cudaMemcpyHostToDevice));
                unpack_y_boundary<<<pack_grid_y, pack_block>>>(d_u_curr, d_recv_buf, Ny_loc + 1,
                                                               Nx_loc + 3, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
            }
            if (left_y >= 0) {
                CUDA_CHECK(cudaMemcpy(d_recv_buf, h_recv_buf.data(), (Nx_loc + 3) * Nz_sz * sizeof(double),
                                     cudaMemcpyHostToDevice));
                unpack_y_boundary<<<pack_grid_y, pack_block>>>(d_u_curr, d_recv_buf, 0,
                                                               Nx_loc + 3, Ny_sz, Nz_sz, 0);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            t_h2d += MPI_Wtime() - t_h2d0;
        }

        t_mpi_comm += MPI_Wtime() - t_comm0;

        t0 = MPI_Wtime();
        laplacian_kernel<<<gridDim, blockDim>>>(
            d_u_curr, d_laplacian, g, Nx_loc, Ny_loc, Nz_loc,
            i_min, i_max, j_min, j_max, Ny_sz, Nz_sz);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        t_kernel_laplacian += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        time_step_kernel<<<gridDim, blockDim>>>(
            d_u_curr, d_u_prev, d_laplacian, d_u_next, coeff,
            i_min, i_max, j_min, j_max, Nz_loc, Ny_sz, Nz_sz);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        t_kernel_timestep += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        apply_bc_kernel<<<bc_blocks, bc_threads>>>(
            d_u_next, px, py, Px, Py, Nx_loc, Ny_loc, Nz_loc, Ny_sz, Nz_sz);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        t_kernel_bc += MPI_Wtime() - t0;

        std::swap(d_u_prev, d_u_curr);
        std::swap(d_u_curr, d_u_next);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double t_step1 = MPI_Wtime();

    double t_err0 = MPI_Wtime();
    size_t error_size = static_cast<size_t>(Nx_loc) * Ny_loc * Nz_loc;
    double *d_errors;
    CUDA_CHECK(cudaMalloc(&d_errors, error_size * sizeof(double)));

    double tfin = Ksteps * tau;
    double t_err_kernel = 0.0, t_err_d2h = 0.0, t_err_reduce = 0.0;

    t0 = MPI_Wtime();
    error_kernel<<<gridDim, blockDim>>>(
        d_u_curr, d_errors, g, i_start, j_start, k_start,
        Nx_loc, Ny_loc, Nz_loc, tfin, omega, Ny_sz, Nz_sz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    t_err_kernel = MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    std::vector<double> h_errors(error_size);
    CUDA_CHECK(cudaMemcpy(h_errors.data(), d_errors, error_size * sizeof(double),
                          cudaMemcpyDeviceToHost));
    t_err_d2h = MPI_Wtime() - t0;

    double local_max_err = *std::max_element(h_errors.begin(), h_errors.end());

    t0 = MPI_Wtime();
    double max_err = 0.0;
    MPI_Reduce(&local_max_err, &max_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    t_err_reduce = MPI_Wtime() - t0;

    double t_err1 = MPI_Wtime();
    double t_total1 = MPI_Wtime();

    if (rank == 0) {
        std::cout << std::setprecision(12);
        std::cout << "N=" << N << " K=" << Ksteps
                  << " nprocs=" << nprocs << " max_error=" << max_err << "\n";
        std::cout << std::setprecision(6)
                  << "timing_init_s=" << (t_init1 - t_init0)
                  << " timing_step_s=" << (t_step1 - t_step0)
                  << " timing_err_s=" << (t_err1 - t_err0)
                  << " timing_total_s=" << (t_total1 - t_total0) << "\n";
        std::cout << "init_malloc_s=" << t_malloc
                  << " init_memset_s=" << t_memset
                  << " init_kernel_s=" << t_init_kernel
                  << " init_bc_s=" << t_init_bc
                  << " init_laplacian_s=" << t_init_laplacian
                  << " init_first_step_s=" << t_init_first_step << "\n";
        std::cout << "kernel_laplacian_s=" << t_kernel_laplacian
                  << " kernel_timestep_s=" << t_kernel_timestep
                  << " kernel_bc_s=" << t_kernel_bc << "\n";
        std::cout << "mpi_comm_s=" << t_mpi_comm
                  << " gpu_h2d_s=" << t_h2d
                  << " gpu_d2h_s=" << t_d2h << "\n";
        std::cout << "err_kernel_s=" << t_err_kernel
                  << " err_d2h_s=" << t_err_d2h
                  << " err_reduce_s=" << t_err_reduce << "\n";
    }

    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    CUDA_CHECK(cudaFree(d_laplacian));
    CUDA_CHECK(cudaFree(d_errors));
    CUDA_CHECK(cudaFree(d_send_buf));
    CUDA_CHECK(cudaFree(d_recv_buf));

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}

