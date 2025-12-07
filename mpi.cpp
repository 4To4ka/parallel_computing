#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mpi.h>

struct Grid {
    int N;
    double Lx, Ly, Lz;
    double hx, hy, hz;
};

inline size_t idx(int i, int j, int k, int Ny_size, int Nz_size) {
    return (static_cast<size_t>(i) * Ny_size + static_cast<size_t>(j)) * Nz_size
         + static_cast<size_t>(k);
}

double u_analytical(double x, double y, double z, double t,
                   double Lx, double Ly, double Lz, double omega) {
    return std::sin(M_PI * x / Lx)
         * std::sin(M_PI * y / Ly)
         * std::sin(2.0 * M_PI * z / Lz)
         * std::cos(omega * t + 2.0 * M_PI);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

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
    const int Np = N + 1;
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

    // Соседи
    int left_x, right_x, left_y, right_y, left_z, right_z;
    MPI_Cart_shift(cart_comm, 0, 1, &left_x, &right_x);
    MPI_Cart_shift(cart_comm, 1, 1, &left_y, &right_y);
    MPI_Cart_shift(cart_comm, 2, 1, &left_z, &right_z);

    int base_nx = N / Px;
    int base_ny = N / Py;
    int base_nz = N / Pz;

    int extra_nx = N % Px;
    int extra_ny = N % Py;
    int extra_nz = N % Pz;

    int Nx_loc = base_nx + (px < extra_nx ? 1 : 0);
    int Ny_loc = base_ny + (py < extra_ny ? 1 : 0);
    int Nz_loc = base_nz + (pz < extra_nz ? 1 : 0);

    int i_start = px * base_nx + std::min(px, extra_nx);
    int j_start = py * base_ny + std::min(py, extra_ny);
    int k_start = pz * base_nz + std::min(pz, extra_nz);

    int Nx_with_halo = Nx_loc + 2;
    int Ny_with_halo = Ny_loc + 2;
    int Nz_with_halo = Nz_loc + 2;

    size_t local_size = static_cast<size_t>(Nx_with_halo + 1) 
                      * (Ny_with_halo + 1) * (Nz_with_halo + 1);

    std::vector<double> u_prev(local_size, 0.0);
    std::vector<double> u_curr(local_size, 0.0);
    std::vector<double> u_next(local_size, 0.0);
    std::vector<double> phi(local_size, 0.0);

    const int Ny_sz = Ny_with_halo + 1;
    const int Nz_sz = Nz_with_halo + 1;

    auto wrap_k_minus = [&](int k) { return (k == 0) ? Nz_loc : (k - 1); };
    auto wrap_k_plus = [&](int k) { return (k == Nz_loc) ? 0 : (k + 1); };

    auto laplacian_at = [&](const std::vector<double>& u, int i, int j, int k) {
        int km = wrap_k_minus(k);
        int kp = wrap_k_plus(k);
        double ux = (u[idx(i-1, j, k, Ny_sz, Nz_sz)] 
                   - 2.0*u[idx(i, j, k, Ny_sz, Nz_sz)]
                   + u[idx(i+1, j, k, Ny_sz, Nz_sz)]) / (g.hx * g.hx);
        double uy = (u[idx(i, j-1, k, Ny_sz, Nz_sz)] 
                   - 2.0*u[idx(i, j, k, Ny_sz, Nz_sz)]
                   + u[idx(i, j+1, k, Ny_sz, Nz_sz)]) / (g.hy * g.hy);
        double uz = (u[idx(i, j, km, Ny_sz, Nz_sz)] 
                   - 2.0*u[idx(i, j, k, Ny_sz, Nz_sz)]
                   + u[idx(i, j, kp, Ny_sz, Nz_sz)]) / (g.hz * g.hz);
        return ux + uy + uz;
    };

    double t_total0 = MPI_Wtime();
    double t_init0 = MPI_Wtime();

    for (int i = 0; i <= Nx_with_halo; ++i) {
        for (int j = 0; j <= Ny_with_halo; ++j) {
            for (int k = 0; k <= Nz_with_halo; ++k) {

                int i_glob = i_start + i - 1;
                int j_glob = j_start + j - 1;
                int k_glob = k_start + k - 1;

                if (k_glob < 0) k_glob += N;
                if (k_glob > N) k_glob -= N;

                double x = i_glob * g.hx;
                double y = j_glob * g.hy;
                double z = k_glob * g.hz;
                phi[idx(i, j, k, Ny_sz, Nz_sz)] = 
                    u_analytical(x, y, z, 0.0, Lx, Ly, Lz, omega);
            }
        }
    }

    if (px == 0) {
        for (int j = 0; j <= Ny_with_halo; ++j)
            for (int k = 0; k <= Nz_with_halo; ++k)
                phi[idx(1, j, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (px == Px-1) {
        for (int j = 0; j <= Ny_with_halo; ++j)
            for (int k = 0; k <= Nz_with_halo; ++k)
                phi[idx(Nx_loc + 1, j, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (py == 0) {
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int k = 0; k <= Nz_with_halo; ++k)
                phi[idx(i, 1, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (py == Py-1) {
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int k = 0; k <= Nz_with_halo; ++k)
                phi[idx(i, Ny_loc + 1, k, Ny_sz, Nz_sz)] = 0.0;
    }

    u_curr = phi;

    u_prev.assign(local_size, 0.0);

    int i_min = (px == 0) ? 2 : 1;
    int i_max = (px == Px-1) ? Nx_loc : (Nx_loc + 1);
    int j_min = (py == 0) ? 2 : 1;
    int j_max = (py == Py-1) ? Ny_loc : (Ny_loc + 1);

    for (int i = i_min; i <= i_max; ++i) {
        for (int j = j_min; j <= j_max; ++j) {
            for (int k = 1; k <= Nz_loc; ++k) {
                u_prev[idx(i, j, k, Ny_sz, Nz_sz)] = 
                    laplacian_at(phi, i, j, k);
            }
        }
    }

    u_next = u_curr;
    for (int i = i_min; i <= i_max; ++i) {
        for (int j = j_min; j <= j_max; ++j) {
            for (int k = 1; k <= Nz_loc; ++k) {
                u_next[idx(i, j, k, Ny_sz, Nz_sz)] = 
                    u_curr[idx(i, j, k, Ny_sz, Nz_sz)]
                    + 0.5 * a2 * tau * tau * u_prev[idx(i, j, k, Ny_sz, Nz_sz)];
            }
        }
    }

    if (px == 0) {
        for (int j = 0; j <= Ny_with_halo; ++j)
            for (int k = 0; k <= Nz_with_halo; ++k)
                u_next[idx(1, j, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (px == Px-1) {
        for (int j = 0; j <= Ny_with_halo; ++j)
            for (int k = 0; k <= Nz_with_halo; ++k)
                u_next[idx(Nx_loc + 1, j, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (py == 0) {
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int k = 0; k <= Nz_with_halo; ++k)
                u_next[idx(i, 1, k, Ny_sz, Nz_sz)] = 0.0;
    }
    if (py == Py-1) {
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int k = 0; k <= Nz_with_halo; ++k)
                u_next[idx(i, Ny_loc + 1, k, Ny_sz, Nz_sz)] = 0.0;
    }

    std::swap(u_prev, u_curr);
    std::swap(u_curr, u_next);

    double t_init1 = MPI_Wtime();
    double t_step0 = MPI_Wtime();

    for (int n = 1; n <= Ksteps - 1; ++n) {
        // Обмен halo-слоями по x
        if (left_x >= 0) {
            std::vector<double> send_buf(Ny_sz * Nz_sz);
            std::vector<double> recv_buf(Ny_sz * Nz_sz);
            int cnt = 0;
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    send_buf[cnt++] = u_curr[idx(1, j, k, Ny_sz, Nz_sz)];
            MPI_Sendrecv(send_buf.data(), cnt, MPI_DOUBLE, left_x, 0,
                        recv_buf.data(), cnt, MPI_DOUBLE, left_x, 1,
                        cart_comm, MPI_STATUS_IGNORE);
            cnt = 0;
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_curr[idx(0, j, k, Ny_sz, Nz_sz)] = recv_buf[cnt++];
        }
        if (right_x >= 0) {
            std::vector<double> send_buf(Ny_sz * Nz_sz);
            std::vector<double> recv_buf(Ny_sz * Nz_sz);
            int cnt = 0;
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    send_buf[cnt++] = u_curr[idx(Nx_loc, j, k, Ny_sz, Nz_sz)];
            MPI_Sendrecv(send_buf.data(), cnt, MPI_DOUBLE, right_x, 1,
                        recv_buf.data(), cnt, MPI_DOUBLE, right_x, 0,
                        cart_comm, MPI_STATUS_IGNORE);
            cnt = 0;
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_curr[idx(Nx_loc + 1, j, k, Ny_sz, Nz_sz)] = recv_buf[cnt++];
        }

        if (left_y >= 0) {
            std::vector<double> send_buf((Nx_with_halo + 1) * Nz_sz);
            std::vector<double> recv_buf((Nx_with_halo + 1) * Nz_sz);
            int cnt = 0;
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    send_buf[cnt++] = u_curr[idx(i, 1, k, Ny_sz, Nz_sz)];
            MPI_Sendrecv(send_buf.data(), cnt, MPI_DOUBLE, left_y, 2,
                        recv_buf.data(), cnt, MPI_DOUBLE, left_y, 3,
                        cart_comm, MPI_STATUS_IGNORE);
            cnt = 0;
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_curr[idx(i, 0, k, Ny_sz, Nz_sz)] = recv_buf[cnt++];
        }
        if (right_y >= 0) {
            std::vector<double> send_buf((Nx_with_halo + 1) * Nz_sz);
            std::vector<double> recv_buf((Nx_with_halo + 1) * Nz_sz);
            int cnt = 0;
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    send_buf[cnt++] = u_curr[idx(i, Ny_loc, k, Ny_sz, Nz_sz)];
            MPI_Sendrecv(send_buf.data(), cnt, MPI_DOUBLE, right_y, 3,
                        recv_buf.data(), cnt, MPI_DOUBLE, right_y, 2,
                        cart_comm, MPI_STATUS_IGNORE);
            cnt = 0;
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_curr[idx(i, Ny_loc + 1, k, Ny_sz, Nz_sz)] = recv_buf[cnt++];
        }

        std::vector<double> send_buf_z((Nx_with_halo + 1) * Ny_sz);
        std::vector<double> recv_buf_z((Nx_with_halo + 1) * Ny_sz);
        int cnt = 0;
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int j = 0; j <= Ny_with_halo; ++j)
                send_buf_z[cnt++] = u_curr[idx(i, j, 1, Ny_sz, Nz_sz)];
        MPI_Sendrecv(send_buf_z.data(), cnt, MPI_DOUBLE, left_z, 4,
                    recv_buf_z.data(), cnt, MPI_DOUBLE, right_z, 4,
                    cart_comm, MPI_STATUS_IGNORE);
        cnt = 0;
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int j = 0; j <= Ny_with_halo; ++j)
                u_curr[idx(i, j, Nz_with_halo, Ny_sz, Nz_sz)] = recv_buf_z[cnt++];

        cnt = 0;
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int j = 0; j <= Ny_with_halo; ++j)
                send_buf_z[cnt++] = u_curr[idx(i, j, Nz_loc, Ny_sz, Nz_sz)];
        MPI_Sendrecv(send_buf_z.data(), cnt, MPI_DOUBLE, right_z, 5,
                    recv_buf_z.data(), cnt, MPI_DOUBLE, left_z, 5,
                    cart_comm, MPI_STATUS_IGNORE);
        cnt = 0;
        for (int i = 0; i <= Nx_with_halo; ++i)
            for (int j = 0; j <= Ny_with_halo; ++j)
                u_curr[idx(i, j, 0, Ny_sz, Nz_sz)] = recv_buf_z[cnt++];

        for (int i = i_min; i <= i_max; ++i) {
            for (int j = j_min; j <= j_max; ++j) {
                for (int k = 1; k <= Nz_loc; ++k) {
                    double lap = laplacian_at(u_curr, i, j, k);
                    u_next[idx(i, j, k, Ny_sz, Nz_sz)] = 
                        2.0 * u_curr[idx(i, j, k, Ny_sz, Nz_sz)]
                        - u_prev[idx(i, j, k, Ny_sz, Nz_sz)]
                        + a2 * tau * tau * lap;
                }
            }
        }

        if (px == 0) {
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_next[idx(1, j, k, Ny_sz, Nz_sz)] = 0.0;
        }
        if (px == Px-1) {
            for (int j = 0; j <= Ny_with_halo; ++j)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_next[idx(Nx_loc + 1, j, k, Ny_sz, Nz_sz)] = 0.0;
        }
        if (py == 0) {
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_next[idx(i, 1, k, Ny_sz, Nz_sz)] = 0.0;
        }
        if (py == Py-1) {
            for (int i = 0; i <= Nx_with_halo; ++i)
                for (int k = 0; k <= Nz_with_halo; ++k)
                    u_next[idx(i, Ny_loc + 1, k, Ny_sz, Nz_sz)] = 0.0;
        }

        std::swap(u_prev, u_curr);
        std::swap(u_curr, u_next);
    }

    double t_step1 = MPI_Wtime();
    double t_err0 = MPI_Wtime();

    double tfin = Ksteps * tau;
    double local_max_err = 0.0;

    for (int i = 1; i <= Nx_loc; ++i) {
        for (int j = 1; j <= Ny_loc; ++j) {
            for (int k = 1; k <= Nz_loc; ++k) {
                int i_glob = i_start + i - 1;
                int j_glob = j_start + j - 1;
                int k_glob = k_start + k - 1;

                double x = i_glob * g.hx;
                double y = j_glob * g.hy;
                double z = k_glob * g.hz;
                double ua = u_analytical(x, y, z, tfin, Lx, Ly, Lz, omega);
                local_max_err = std::max(local_max_err,
                    std::abs(u_curr[idx(i, j, k, Ny_sz, Nz_sz)] - ua));
            }
        }
    }

    double max_err = 0.0;
    MPI_Reduce(&local_max_err, &max_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double t_err1 = MPI_Wtime();
    double t_total1 = MPI_Wtime();

    if (rank == 0) {
        std::cout << std::setprecision(12);
        std::cout << "N=" << N
                  << " K=" << Ksteps
                  << " Lx=" << Lx << " Ly=" << Ly << " Lz=" << Lz
                  << " tau=" << tau
                  << " nprocs=" << nprocs
                  << " max_error=" << max_err << "\n";
        std::cout << std::setprecision(6)
                  << "timing_init_s=" << (t_init1 - t_init0)
                  << " timing_step_s=" << (t_step1 - t_step0)
                  << " timing_err_s=" << (t_err1 - t_err0)
                  << " timing_total_s=" << (t_total1 - t_total0)
                  << " mpi_wtick_s=" << MPI_Wtick() << "\n";
    }

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
