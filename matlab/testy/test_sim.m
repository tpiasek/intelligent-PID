
function tests = test_sim
    tests = functiontests(localfunctions);
end

%% Inicjalizacja

function setupOnce(testCase)

    projectDir = fileparts(fileparts(mfilename('fullpath')));

    % Zamkniecie oryginalnego modelu przed testami
    if bdIsLoaded('schemat')
        if strcmp(get_param('schemat', 'Dirty'), 'on')
            error('Zapisz model schemat.slx przed uruchomieniem testow.');
        end
        close_system('schemat', 0);
    end

    % Tymczasowy folder
    tempDir = tempname;
    mkdir(tempDir);

    originalDir = pwd;

    testCase.addTeardown(@cleanupFolder, ...
        originalDir, tempDir);

    copyfile(fullfile(projectDir, 'init.m'), tempDir);
    copyfile(fullfile(projectDir, 'ZN.m'), tempDir);
    copyfile(fullfile(projectDir, 'schemat.slx'), tempDir);

    cd(tempDir);

    testCase.TestData.data = runAutomation();
end
%% Uruchomienie rzeczywistego skryptu ZN.m

function data = runAutomation()

    % Uruchomienie ZN w Base Workspace
    evalin('base', 'ZN;');

    % Parametry symulacji
    data.Ts = evalin('base', 'Ts');
    data.h = evalin('base', 'h');
    data.Tsim = evalin('base', 'Tsim');

    % Konfiguracja solvera
    data.solver = get_param('schemat', 'Solver');
    data.solverType = get_param('schemat', 'SolverType');

    data.fixedStep = str2double( ...
        get_param('schemat', 'FixedStep'));

    % Parametry scenariuszy
    data.tau_vec = evalin('base', 'tau_vec');
    data.r_vec = evalin('base', 'r_vec');
    data.umax_vec = evalin('base', 'umax_vec');
    data.N = evalin('base', 'N');
    data.N_scenarios = evalin('base', 'N_scenarios');

    % Wyniki ostatniej symulacji
    data.out = evalin('base', 'simOut');

    % Dane wygenerowane przez ZN.m
    data.T = readtable('baseline_data.csv');
end

%% TEST 1 - konfiguracja solvera

function testSolverConfiguration(testCase)

    d = testCase.TestData.data;

    verifyEqual(testCase, d.solver, 'ode1');

    verifyEqual(testCase, d.solverType, ...
        'Fixed-step');

    verifyEqual(testCase, d.h, 0.005, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, d.fixedStep, 0.005, ...
        'AbsTol', 1e-10);
end

%% TEST 2 - krok probkowania

function testSamplingTime(testCase)

    d = testCase.TestData.data;

    t = d.out.sim_y.Time(:);

    verifyEqual(testCase, d.Ts, 0.05, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, diff(t), ...
        0.05 * ones(numel(t)-1, 1), ...
        'AbsTol', 1e-8);
end

%% TEST 3 - czas symulacji

function testSimulationDuration(testCase)

    d = testCase.TestData.data;

    t = d.out.sim_y.Time(:);

    verifyEqual(testCase, d.Tsim, 40);

    verifyEqual(testCase, t(1), 0, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, t(end), 40, ...
        'AbsTol', 1e-8);
end

%% TEST 4 - liczba probek

function testSampleCount(testCase)

    d = testCase.TestData.data;

    verifyEqual(testCase, d.N, 800);

    signals = {'sim_y', 'sim_u_pid', ...
               'sim_u_real', 'sim_r'};

    for i = 1:numel(signals)

        sig = d.out.get(signals{i});

        verifyEqual(testCase, ...
            numel(sig.Time), 801);

        verifyEqual(testCase, ...
            numel(sig.Data), 801);
    end
end

%% TEST 5 - synchronizacja sygnalow

function testSignalSynchronization(testCase)

    d = testCase.TestData.data;

    t_expected = (0:800)' * 0.05;

    signals = {'sim_y', 'sim_u_pid', ...
               'sim_u_real', 'sim_r'};

    for i = 1:numel(signals)

        sig = d.out.get(signals{i});

        verifyEqual(testCase, ...
            sig.Time(:), t_expected, ...
            'AbsTol', 1e-8);
    end
end

%% TEST 6 - poprawnosc numeryczna sygnalow

function testFiniteSignals(testCase)

    d = testCase.TestData.data;

    signals = {'sim_y', 'sim_u_pid', ...
               'sim_u_real', 'sim_r'};

    for i = 1:numel(signals)

        sig = d.out.get(signals{i});

        values = double(sig.Data(:));

        verifyTrue(testCase, ...
            all(isfinite(values)));
    end
end

%% TEST 7 - konfiguracja scenariuszy

function testScenarioConfiguration(testCase)

    d = testCase.TestData.data;

    verifyEqual(testCase, d.tau_vec, ...
        [0 0.1 0.25 0.5 0.75 1], ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, d.r_vec, ...
        [0.3 0.6 1.0 1.5 2.0], ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, d.umax_vec, ...
        [1.5 2.0 3.0], ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, d.N_scenarios, 90);

    % Wszystkie oczekiwane kombinacje parametrow
    [tau_grid, r_grid, umax_grid] = ndgrid( ...
        d.tau_vec, d.r_vec, d.umax_vec);

    expected = sortrows([tau_grid(:), ...
                         r_grid(:), umax_grid(:)]);

    actual = unique( ...
        d.T{:, {'tau_s', 'ref_r', 'umax'}}, ...
        'rows');

    verifyEqual(testCase, sortrows(actual), ...
        expected, 'AbsTol', 1e-10);
end

%% TEST 8 - dopasowanie eksportu do Pythona

function testExportAlignment(testCase)

    d = testCase.TestData.data;

    % Dane ostatniego scenariusza
    T_last = d.T(d.T.scenario_id == 90, :);

    verifyEqual(testCase, height(T_last), 800);

    % Dane bezposrednio z Simulinka
    t = d.out.sim_y.Time(:);
    y = double(d.out.sim_y.Data(:));

    u_pid = double(d.out.sim_u_pid.Data(:));
    u_real = double(d.out.sim_u_real.Data(:));

    % Wyjscie obiektu na koncu kroku
    verifyEqual(testCase, T_last.time, ...
        t(2:end), 'AbsTol', 1e-8);

    verifyEqual(testCase, T_last.y_out, ...
        y(2:end), 'AbsTol', 1e-8);

    % Sterowanie na poczatku kroku
    verifyEqual(testCase, T_last.u_pid, ...
        u_pid(1:end-1), 'AbsTol', 1e-8);

    verifyEqual(testCase, T_last.u_real, ...
        u_real(1:end-1), 'AbsTol', 1e-8);
end

%% Usuniecie plikow tymczasowych

function cleanupFolder(originalDir, tempDir)

    % Zamkniecie tymczasowego modelu
    if bdIsLoaded('schemat')
        close_system('schemat', 0);
    end

    % Powrot do folderu projektu
    cd(originalDir);

    % Usuniecie plikow tymczasowych
    if isfolder(tempDir)
        rmdir(tempDir, 's');
    end
end