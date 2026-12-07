
function tests = test_baseline
    tests = functiontests(localfunctions);
end

%% Inicjalizacja

function setupOnce(testCase)

    projectDir = fileparts(fileparts(mfilename('fullpath')));

    filePath = fullfile(projectDir, 'baseline_data.csv');

    testCase.TestData.filePath = filePath;

    if isfile(filePath)
        testCase.TestData.T = readtable(filePath);
    else
        testCase.TestData.T = table();
    end
end

%% TEST 1 - istnienie pliku

function testFileExists(testCase)

    verifyTrue(testCase, ...
        isfile(testCase.TestData.filePath));
end

%% TEST 2 - struktura pliku CSV

function testColumnNames(testCase)

    T = testCase.TestData.T;

    expected = {'time', 'ref_r', 'u_pid', ...
                'u_real', 'y_out', 'scenario_id', ...
                'tau_s', 'umax'};

    verifyEqual(testCase, width(T), 8);

    verifyEqual(testCase, ...
        T.Properties.VariableNames, expected);
end

%% TEST 3 - liczba wierszy

function testRowCount(testCase)

    T = testCase.TestData.T;

    verifyEqual(testCase, height(T), 72000);
end

%% TEST 4 - liczba scenariuszy

function testScenarioCount(testCase)

    T = testCase.TestData.T;

    ids = unique(T.scenario_id);

    verifyEqual(testCase, numel(ids), 90);

    verifyEqual(testCase, ids(:), (1:90)');
end

%% TEST 5 - liczba probek na scenariusz

function testSamplesPerScenario(testCase)

    T = testCase.TestData.T;

    for id = 1:90

        T_case = T(T.scenario_id == id, :);

        verifyEqual(testCase, height(T_case), 800, ...
            sprintf('Scenariusz %d', id));
    end
end

%% TEST 6 - siatka czasowa

function testTimeGrid(testCase)

    T = testCase.TestData.T;

    Ts = 0.05;
    N = 800;

    t_expected = (1:N)' * Ts;

    for id = 1:90

        T_case = T(T.scenario_id == id, :);

        verifyEqual(testCase, ...
            T_case.time, t_expected, ...
            'AbsTol', 1e-8, ...
            sprintf('Scenariusz %d', id));
    end
end

%% TEST 7 - poprawnosc numeryczna danych

function testFiniteData(testCase)

    T = testCase.TestData.T;

    % Wszystkie kolumny powinny byc numeryczne
    verifyTrue(testCase, ...
        all(varfun(@isnumeric, T, ...
        'OutputFormat', 'uniform')));

    data = T{:,:};

    % Brak NaN oraz Inf
    verifyTrue(testCase, ...
        all(isfinite(data), 'all'));

    % Brak ujemnych poziomow cieczy
    verifyGreaterThanOrEqual(testCase, ...
        min(T.y_out), -1e-10);
end

%% TEST 8 - parametry scenariuszy

function testScenarioParameters(testCase)

    T = testCase.TestData.T;

    % Parametry zgodne z Pythonem
    tau_vec = [0 0.1 0.25 0.5 0.75 1];
    r_vec = [0.3 0.6 1.0 1.5 2.0];
    umax_vec = [1.5 2.0 3.0];

    % Oczekiwane kombinacje parametrow
    [tau_grid, r_grid, umax_grid] = ndgrid( ...
        tau_vec, r_vec, umax_vec);

    expected = sortrows([tau_grid(:), ...
                         r_grid(:), umax_grid(:)]);

    actual = unique( ...
        T{:, {'tau_s', 'ref_r', 'umax'}}, ...
        'rows');

    verifyEqual(testCase, ...
        sortrows(actual), expected, ...
        'AbsTol', 1e-10);

    % Stalosc parametrow w ramach scenariusza
    scenarios = zeros(90, 3);

    for id = 1:90

        T_case = T(T.scenario_id == id, :);

        verifyEqual(testCase, ...
            numel(unique(T_case.tau_s)), 1);

        verifyEqual(testCase, ...
            numel(unique(T_case.ref_r)), 1);

        verifyEqual(testCase, ...
            numel(unique(T_case.umax)), 1);

        scenarios(id,:) = [T_case.tau_s(1), ...
                           T_case.ref_r(1), ...
                           T_case.umax(1)];
    end

    % Kazdy scenariusz odpowiada innej kombinacji
    verifyEqual(testCase, ...
        sortrows(scenarios), expected, ...
        'AbsTol', 1e-10);
end

%% TEST 9 - ograniczenia nasycenia

function testSaturationLimits(testCase)

    T = testCase.TestData.T;

    Umin = 0;
    tol = 1e-8;

    verifyTrue(testCase, ...
        all(T.u_real >= Umin - tol));

    verifyTrue(testCase, ...
        all(T.u_real <= T.umax + tol));
end

%% TEST 10 - zgodnosc sygnalow przed i po nasyceniu

function testSaturationConsistency(testCase)

    T = testCase.TestData.T;

    Umin = 0;

    % Teoretyczny sygnal po nasyceniu
    u_expected = min(max(T.u_pid, Umin), T.umax);

    verifyEqual(testCase, ...
        T.u_real, u_expected, ...
        'AbsTol', 1e-8);

    % Potwierdzenie wystapienia nasycenia
    verifyTrue(testCase, ...
        any(T.u_pid > T.umax));

    verifyTrue(testCase, ...
        any(T.u_pid < Umin));
end
