init;
model_name = 'schemat.slx';

% Scenariusze zgodne z implementacja Python
tau_samples = [0, 2, 5, 10, 15, 20];
tau_vec = tau_samples * Ts;

r_vec = [0.3, 0.6, 1.0, 1.5, 2.0];
umax_vec = [1.5, 2.0, 3.0];

N = round(Tsim / Ts);
N_scenarios = numel(tau_vec) * ...
              numel(r_vec) * ...
              numel(umax_vec);

results_table = zeros(N * N_scenarios, 8);
scenario_id = 1;

fprintf('Uruchamianie symulacji\n');

for t_idx = 1:length(tau_vec)
    for r_idx = 1:length(r_vec)
        for u_idx = 1:length(umax_vec)

            tau = tau_vec(t_idx);
            r = r_vec(r_idx);
            Umax = umax_vec(u_idx);

            simOut = sim(model_name, ...
                'StopTime', num2str(Tsim));

            % Pobranie sygnalow
            t_sim = simOut.sim_y.Time(:);

            y_out = double(simOut.sim_y.Data(:));
            u_pid = double(simOut.sim_u_pid.Data(:));
            u_real = double(simOut.sim_u_real.Data(:));

            % Weryfikacja liczby probek
            assert(numel(t_sim) == N+1 && ...
                   numel(y_out) == N+1 && ...
                   numel(u_pid) == N+1 && ...
                   numel(u_real) == N+1, ...
                   'Nieprawidlowa liczba probek');

            % Weryfikacja siatki czasowej
            t_expected = (0:N)' * Ts;

            assert(all(abs(t_sim-t_expected) < 1e-8), ...
                'Nieprawidlowa siatka czasowa');

            % Dopasowanie probek do implementacji Python
            t_sim = t_sim(2:end);
            y_out = y_out(2:end);

            u_pid = u_pid(1:end-1);
            u_real = u_real(1:end-1);

            % Parametry scenariusza
            r_sim = r * ones(N,1);
            sc_id = scenario_id * ones(N,1);
            tau_c = tau * ones(N,1);
            umax_c = Umax * ones(N,1);

            temp_data = [t_sim, r_sim, u_pid, ...
                         u_real, y_out, sc_id, ...
                         tau_c, umax_c];

            % Zapis wynikow scenariusza
            rows = (scenario_id-1)*N + (1:N);
            results_table(rows,:) = temp_data;

            fprintf('Scenariusz %d/%d\n', ...
                scenario_id, N_scenarios);

            scenario_id = scenario_id + 1;
        end
    end
end

% Eksport do CSV
data_headers = {'time', 'ref_r', 'u_pid', ...
                'u_real', 'y_out', 'scenario_id', ...
                'tau_s', 'umax'};

T_out = array2table(results_table, ...
    'VariableNames', data_headers);

writetable(T_out, 'baseline_data.csv', ...
    'Delimiter', ',');

fprintf('\nZapisano baseline_data.csv\n');
fprintf('Liczba scenariuszy: %d\n', N_scenarios);
fprintf('Probki na scenariusz: %d\n', N);
fprintf('Liczba wierszy: %d\n', height(T_out));