
function tests = test_pid
    tests = functiontests(localfunctions);
end

%% Inicjalizacja

function setupOnce(testCase)
    testCase.TestData.params = loadInitData();
end

function p = loadInitData()

    init;

    p.K = K;
    p.Ta = Ta;
    p.Tb = Tb;
    p.y0 = y0;
    p.Ts = Ts;
    p.h = h;
    p.Kp = Kp;
    p.Ki = Ki;
    p.Kd = Kd;
    p.y1_init = y1_init;
    p.u_init = u_init;
    p.t_step_ref = t_step_ref;
    p.Tsim = Tsim;
end

%% Funkcja pomocnicza - symulacja PID

function out = simulatePID(testCase, r, tau, umax, Kt)

    p = testCase.TestData.params;

    in = Simulink.SimulationInput('schemat');

    names = fieldnames(p);

    for i = 1:numel(names)
        in = in.setVariable(names{i}, p.(names{i}));
    end

    in = in.setVariable('r', r);
    in = in.setVariable('tau', tau);
    in = in.setVariable('Umin', 0);
    in = in.setVariable('Umax', umax);
    in = in.setVariable('Kt', Kt);

    in = in.setModelParameter( ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'ode1', ...
        'FixedStep', num2str(p.h), ...
        'StopTime', num2str(p.Tsim), ...
        'ReturnWorkspaceOutputs', 'on');

    out = sim(in);
end

%% TEST 1 - osiagniecie wartosci zadanej

function testSetpointTracking(testCase)

    r = 1.0;

    out = simulatePID(testCase, r, 0, 3, 1);

    y = double(out.sim_y.Data(:));

    verifyEqual(testCase, y(end), r, ...
        'AbsTol', 0.01);

    verifyTrue(testCase, all(isfinite(y)));
end

%% TEST 2 - ograniczenia sterowania

function testControlLimits(testCase)

    Umin = 0;
    Umax = 1.5;

    out = simulatePID(testCase, 2, 0, Umax, 1);

    u = double(out.sim_u_real.Data(:));

    verifyGreaterThanOrEqual(testCase, ...
        min(u), Umin - 1e-8);

    verifyLessThanOrEqual(testCase, ...
        max(u), Umax + 1e-8);

    verifyTrue(testCase, all(isfinite(u)));
end

%% TEST 3 - poprawnosc saturacji

function testSaturation(testCase)

    Umin = 0;
    Umax = 1.5;

    out = simulatePID(testCase, 1, 0, Umax, 1);

    u_pid = double(out.sim_u_pid.Data(:));
    u_real = double(out.sim_u_real.Data(:));

    % Oczekiwany sygnal po nasyceniu
    u_expected = min(max(u_pid, Umin), Umax);

    verifyEqual(testCase, u_real, u_expected, ...
        'AbsTol', 1e-8);

    % Potwierdzenie wystapienia nasycenia
    verifyTrue(testCase, any(u_pid > Umax));
end

%% TEST 4 - skutecznosc Anti-Windup

function testAntiWindup(testCase)

    r = 1.0;
    Umax = 1.5;

    % Bez Anti-Windup
    out_no_aw = simulatePID(testCase, r, 0, Umax, 0);

    % Z Anti-Windup
    out_aw = simulatePID(testCase, r, 0, Umax, 1);

    y_no_aw = double(out_no_aw.sim_y.Data(:));
    y_aw = double(out_aw.sim_y.Data(:));

    % Przeregulowanie procentowe
    overshoot_no_aw = max(0, ...
        (max(y_no_aw) - r)/r * 100);

    overshoot_aw = max(0, ...
        (max(y_aw) - r)/r * 100);

    fprintf('\nPrzeregulowanie bez AW: %.2f %%\n', ...
        overshoot_no_aw);

    fprintf('Przeregulowanie z AW: %.2f %%\n', ...
        overshoot_aw);

    verifyLessThan(testCase, ...
        overshoot_aw, overshoot_no_aw);

    verifyEqual(testCase, y_aw(end), r, ...
        'AbsTol', 0.02);
end

%% TEST 5 - regulator PID z opoznieniem

function testPIDWithDelay(testCase)

    r = 1.0;
    tau = 0.25;
    Umax = 1.5;

    out = simulatePID(testCase, r, tau, Umax, 1);

    y = double(out.sim_y.Data(:));
    u = double(out.sim_u_real.Data(:));

    verifyTrue(testCase, all(isfinite(y)));
    verifyTrue(testCase, all(isfinite(u)));

    verifyEqual(testCase, y(end), r, ...
        'AbsTol', 0.02);

    verifyGreaterThanOrEqual(testCase, ...
        min(u), -1e-8);

    verifyLessThanOrEqual(testCase, ...
        max(u), Umax + 1e-8);
end

%% TEST 6 - nieosiagalna wartosc zadana

function testUnreachableSetpoint(testCase)

    r = 5.0;
    Umax = 1.5;

    out = simulatePID(testCase, r, 0, Umax, 1);

    y = double(out.sim_y.Data(:));
    u_pid = double(out.sim_u_pid.Data(:));
    u_real = double(out.sim_u_real.Data(:));

    % Maksymalna osiagalna wartosc ustalona
    p = testCase.TestData.params;
    y_max = (p.K * Umax)^2 / (4*p.y0);

    verifyTrue(testCase, all(isfinite(y)));
    verifyTrue(testCase, all(isfinite(u_pid)));
    verifyTrue(testCase, all(isfinite(u_real)));

    verifyLessThanOrEqual(testCase, ...
        max(u_real), Umax + 1e-8);

    verifyGreaterThanOrEqual(testCase, ...
        min(u_real), -1e-8);

    verifyEqual(testCase, y(end), y_max, ...
        'AbsTol', 0.02);

    verifyLessThan(testCase, y(end), r);

    verifyEqual(testCase, u_real(end), Umax, ...
        'AbsTol', 1e-8);
end
