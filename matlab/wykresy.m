
init;
model_name = 'schemat.slx';

%% WYKRES 1: Identyfikacja Zieglera-Nicholsa

figure('Name', 'Wykres 1: Identyfikacja Z-N');

plot(t_step, y_step, 'b', 'LineWidth', 2);
hold on;

t_tangent = max(0, L):0.1:(L + Tz + 1);
y_tangent = max_slope * (t_tangent - t_przeg) + y_przeg;

plot(t_tangent, y_tangent, 'r--', 'LineWidth', 1.5);
plot(t_przeg, y_przeg, 'ro', 'MarkerFaceColor', 'r');

grid on;
xlim([0 15]);
ylim([0 2.2]);

title('Odpowiedź skokowa zlinearyzowanego obiektu G_{lin}(s)');
xlabel('Czas [s]');
ylabel('\Delta y(t)');

legend('G_{lin}(s)', 'Styczna', 'Punkt przegięcia', ...
       'Location', 'southeast');

exportgraphics(gcf, 'Identyfikacja Z-N.pdf');


%% WYKRES 2: Porownanie obiektu nieliniowego i LTI

r = 1.5;
tau = 0.0;
Umin = 0.0;
Umax = 3.0;
Kt = 1;

simOut = sim(model_name, 'StopTime', num2str(Tsim));

% Pobranie wynikow symulacji
t_sim_out = simOut.sim_y.Time(:);

u_real_vec = double(simOut.sim_u_real.Data(:));
y_out_vec = double(simOut.sim_y.Data(:));

% Nominalny sygnal sterujacy
u0 = 2*y0/K;

% Sterowanie w postaci odchylenia od punktu pracy
delta_u = u_real_vec - u0;

% Model liniowy w przestrzeni stanow
% Stany: odchylenia poziomow obu zbiornikow

A = [-1/Ta, 0;
      1/Tb, -1/Tb];

B = [K/Ta; 0];
C = [0, 1];
D = 0;

G_lin_ss = ss(A, B, C, D);

% Dyskretyzacja ZOH na potrzeby odtworzenia sterowania
G_lin_d = c2d(G_lin_ss, Ts, 'zoh');

% Warunki poczatkowe w zmiennych odchylkowych
x0_lin = [y1_init - y0;
         -y0];

% Odpowiedz modelu liniowego
delta_y = lsim(G_lin_d, delta_u, t_sim_out, x0_lin);

% Powrot do wartosci bezwzglednych
y_lin = y0 + delta_y;

figure('Name', 'Wykres 2: Nieliniowy vs LTI');

plot(t_sim_out, y_out_vec, 'b', 'LineWidth', 2);
hold on;

plot(t_sim_out, y_lin, 'r--', 'LineWidth', 1.5);

grid on;
xlabel('Czas [s]');
ylabel('y(t)');

title('Porównanie obiektu nieliniowego i modelu zlinearyzowanego');

legend('Obiekt nieliniowy', ...
       'Model zlinearyzowany G_{lin}(s)', ...
       'Location', 'southeast');

exportgraphics(gcf, 'Nieliniowy vs LTI.pdf');


%% WYKRES 3: Saturacja i Anti-Windup

% Wspolne parametry obu symulacji
r = 1.0;
tau = 0.0;
Umin = 0.0;
Umax = 1.5;

% Symulacja bez Anti-Windup
Kt = 0;
out_no_aw = sim(model_name, 'StopTime', num2str(Tsim));

% Symulacja z Anti-Windup
Kt = 1;
out_aw = sim(model_name, 'StopTime', num2str(Tsim));

% Pobranie sygnalow
t_y_aw = out_aw.sim_y.Time(:);
y_aw = double(out_aw.sim_y.Data(:));

t_y_no_aw = out_no_aw.sim_y.Time(:);
y_no_aw = double(out_no_aw.sim_y.Data(:));

t_u_pid = out_aw.sim_u_pid.Time(:);
u_pid_vec = double(out_aw.sim_u_pid.Data(:));

t_u_real = out_aw.sim_u_real.Time(:);
u_real_vec = double(out_aw.sim_u_real.Data(:));

figure('Name', 'Wykres 3: Saturacja i Anti-Windup');

% Gorny wykres - dzialanie nasycenia
subplot(2,1,1);

plot(t_u_pid, u_pid_vec, 'r--', 'LineWidth', 1.5);
hold on;

plot(t_u_real, u_real_vec, 'b', 'LineWidth', 2);

yline(Umax, 'k:', 'Umax');
yline(Umin, 'k:', 'Umin');

grid on;
ylabel('u(t)');

title('Sygnały sterujące przed i po nasyceniu');

legend('u_{PID} (przed nasyceniem)', ...
       'u_{real} (po nasyceniu)', ...
       'Location', 'best');

% Dolny wykres - wplyw Anti-Windup na odpowiedz
subplot(2,1,2);

plot(t_y_no_aw, y_no_aw, 'r--', 'LineWidth', 1.5);
hold on;

plot(t_y_aw, y_aw, 'b', 'LineWidth', 2);

yline(r, 'k:', 'Wartość zadana');

grid on;
xlabel('Czas [s]');
ylabel('y(t)');

title('Wpływ mechanizmu Anti-Windup na jakość regulacji');

legend('Bez Anti-Windup', ...
       'Z Anti-Windup', ...
       'Location', 'best');

exportgraphics(gcf, 'Saturacja i Anti-Windup.pdf');

% Przywrocenie domyslnego wspolczynnika Anti-Windup
Kt = 1;

fprintf('\nWygenerowano wszystkie trzy wykresy.\n');
