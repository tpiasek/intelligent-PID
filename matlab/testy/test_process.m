
function tests = test_process
    tests = functiontests(localfunctions);
end

%% Przygotowanie modelu testowego

function setupOnce(testCase)

    % Utworzenie tymczasowej kopii modelu
    projectDir = fileparts(fileparts(mfilename('fullpath')));
    tempDir = tempname;
    mkdir(tempDir);

    [~, uniqueName] = fileparts(tempDir);
    mdl = ['process_' uniqueName];

    modelPath = fullfile(tempDir, [mdl '.slx']);

    testCase.addTeardown(@cleanupModel, mdl, tempDir);

    copyfile(fullfile(projectDir, 'schemat.slx'), modelPath);
    load_system(modelPath);

    % Odlaczenie regulatora PID
    delete_line(mdl, ...
        'Discrete PID Controller/1', 'saturation/1');

    delete_line(mdl, ...
        'Discrete PID Controller/1', 'To Workspace1/1');

    delete_line(mdl, ...
        'Add/1', 'Discrete PID Controller/1');

    delete_line(mdl, ...
        'saturation/1', 'Discrete PID Controller/2');

    delete_block([mdl '/Discrete PID Controller']);

    % Usuniecie wezla uchybu
    delete_line(mdl, 'Step/1', 'Add/1');
    delete_line(mdl, 'Zbiornik 2/1', 'Add/2');
    delete_block([mdl '/Add']);

    % Stale sterowanie zamiast regulatora PID
    add_block('simulink/Sources/Constant', ...
        [mdl '/Test Input'], ...
        'Value', 'u_test', ...
        'SampleTime', 'Ts', ...
        'Position', [110 65 165 100]);

    add_line(mdl, 'Test Input/1', 'saturation/1', ...
        'autorouting', 'on');

    add_line(mdl, 'Test Input/1', 'To Workspace1/1', ...
        'autorouting', 'on');

    % Dodatkowa rejestracja poziomu pierwszego zbiornika
    add_block('simulink/Sinks/To Workspace', ...
        [mdl '/Test Y1'], ...
        'VariableName', 'sim_y1', ...
        'SaveFormat', 'Timeseries', ...
        'SampleTime', 'Ts', ...
        'MaxDataPoints', 'inf');

    add_line(mdl, 'Zbiornik 1/1', 'Test Y1/1', ...
        'autorouting', 'on');

    testCase.TestData.model = mdl;
end

%% Funkcja pomocnicza - symulacja petli otwartej

function out = simulateProcess(testCase, u, tau, umax, Tsim)

    mdl = testCase.TestData.model;

    in = Simulink.SimulationInput(mdl);

    % Parametry zgodne z init.m
    in = in.setVariable('K', 2.0);
    in = in.setVariable('Ta', 3.0);
    in = in.setVariable('Tb', 2.0);
    in = in.setVariable('y0', 1.0);
    in = in.setVariable('Ts', 0.05);

    in = in.setVariable('tau', tau);
    in = in.setVariable('Umin', 0.0);
    in = in.setVariable('Umax', umax);

    in = in.setVariable('y1_init', 0);
    in = in.setVariable('u_init', 0);
    in = in.setVariable('t_step_ref', 0);
    in = in.setVariable('r', 0);
    in = in.setVariable('u_test', u);

    % Konfiguracja solvera
    in = in.setModelParameter( ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'ode1', ...
        'FixedStep', '0.005', ...
        'StopTime', num2str(Tsim), ...
        'ReturnWorkspaceOutputs', 'on');

    out = sim(in);
end

%% TEST 1 - warunki poczatkowe

function testInitialConditions(testCase)

    out = simulateProcess(testCase, 1, 0, 100, 1);

    y1 = double(out.sim_y1.Data(:));
    y2 = double(out.sim_y.Data(:));

    verifyEqual(testCase, y1(1), 0, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, y2(1), 0, ...
        'AbsTol', 1e-10);
end

%% TEST 2 - zerowe sterowanie

function testZeroInput(testCase)

    out = simulateProcess(testCase, 0, 0, 100, 10);

    y1 = double(out.sim_y1.Data(:));
    y2 = double(out.sim_y.Data(:));

    verifyEqual(testCase, y1, zeros(size(y1)), ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, y2, zeros(size(y2)), ...
        'AbsTol', 1e-10);
end

%% TEST 3 - nominalna wartosc sterowania

function testSteadyStateNominal(testCase)

    out = simulateProcess(testCase, 1, 0, 100, 100);

    y1 = double(out.sim_y1.Data(:));
    y2 = double(out.sim_y.Data(:));

    % Teoretyczny stan ustalony: y = 1

    verifyEqual(testCase, y1(end), 1, ...
        'AbsTol', 0.01);

    verifyEqual(testCase, y2(end), 1, ...
        'AbsTol', 0.01);
end

%% TEST 4 - sterowanie poza punktem nominalnym

function testSteadyStateLargeInput(testCase)

    out = simulateProcess(testCase, 1.8, 0, 100, 150);

    y1 = double(out.sim_y1.Data(:));
    y2 = double(out.sim_y.Data(:));

    % Teoretyczny stan ustalony: y = 3.24

    verifyEqual(testCase, y1(end), 3.24, ...
        'AbsTol', 0.01);

    verifyEqual(testCase, y2(end), 3.24, ...
        'AbsTol', 0.01);
end

%% TEST 5 - saturacja

function testSaturation(testCase)

    % Sterowanie znacznie przekraczajace ograniczenie
    out_a = simulateProcess(testCase, 100, 0, 1.5, 25);

    % Sterowanie rowne ograniczeniu
    out_b = simulateProcess(testCase, 1.5, 0, 1.5, 25);

    ya = double(out_a.sim_y.Data(:));
    yb = double(out_b.sim_y.Data(:));

    ua = double(out_a.sim_u_real.Data(:));

    verifyEqual(testCase, ya, yb, ...
        'AbsTol', 1e-8);

    verifyEqual(testCase, ua, 1.5*ones(size(ua)), ...
        'AbsTol', 1e-10);
end

%% TEST 6 - opoznienie transportowe

function testTransportDelay(testCase)

    Ts = 0.05;
    tau = 0.5;

    out_no_delay = simulateProcess( ...
        testCase, 1, 0, 100, 10);

    out_delay = simulateProcess( ...
        testCase, 1, tau, 100, 10);

    y_no_delay = double(out_no_delay.sim_y.Data(:));
    y_delay = double(out_delay.sim_y.Data(:));

    t = out_delay.sim_y.Time(:);

    % Brak reakcji przed zakonczeniem opoznienia
    verifyEqual(testCase, ...
        y_delay(t <= tau + 1e-10), ...
        zeros(sum(t <= tau + 1e-10), 1), ...
        'AbsTol', 1e-10);

    % Reakcja obiektu po opoznieniu
    verifyGreaterThan(testCase, ...
        max(y_delay(t > tau)), 0);

    % Odpowiedz przesunieta o 10 probek
    d = round(tau/Ts);

    verifyEqual(testCase, ...
        y_delay(d+1:end), ...
        y_no_delay(1:end-d), ...
        'AbsTol', 1e-6);
end

%% TEST 7 - poprawnosc numeryczna

function testFiniteOutput(testCase)

    out = simulateProcess(testCase, 3, 1, 3, 40);

    y1 = double(out.sim_y1.Data(:));
    y2 = double(out.sim_y.Data(:));
    u = double(out.sim_u_real.Data(:));

    verifyTrue(testCase, all(isfinite(y1)));
    verifyTrue(testCase, all(isfinite(y2)));
    verifyTrue(testCase, all(isfinite(u)));

    verifyTrue(testCase, all(y1 >= -1e-10));
    verifyTrue(testCase, all(y2 >= -1e-10));
end

%% Usuniecie tymczasowego modelu

function cleanupModel(mdl, tempDir)

    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end

    if isfolder(tempDir)
        rmdir(tempDir, 's');
    end
end
