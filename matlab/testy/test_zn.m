
function tests = test_zn
    tests = functiontests(localfunctions);
end

%% Inicjalizacja

function setupOnce(testCase)
    testCase.TestData = loadInitData();
end

function data = loadInitData()

    % Uruchomienie skryptu w osobnej przestrzeni roboczej
    init;

    data.G_lin = G_lin;
    data.y_step = y_step;
    data.t_step = t_step;
    data.t_przeg = t_przeg;
    data.max_slope = max_slope;
    data.L = L;
    data.Tz = Tz;
    data.Kp = Kp;
    data.Ki = Ki;
    data.Kd = Kd;
    data.y_ust_teor = y_ust_teor;
    data.u_test = u_test;
end

%% Test 1 - transmitancja zlinearyzowanego obiektu

function testTransferFunction(testCase)

    G = testCase.TestData.G_lin;

    [num, den] = tfdata(G, 'v');

    % Usuniecie zer wiodacych z licznika
    num = num(find(num ~= 0, 1, 'first'):end);

    verifyEqual(testCase, num, 2, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, den, [6 5 1], ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, dcgain(G), 2, ...
        'AbsTol', 1e-10);

    verifyTrue(testCase, isstable(G));
end

%% Test 2 - odpowiedz skokowa

function testStepResponse(testCase)

    y = testCase.TestData.y_step;
    t = testCase.TestData.t_step;

    % Analityczna odpowiedz skokowa obiektu
    y_ref = 2 * (1 - 3*exp(-t/3) + 2*exp(-t/2));

    verifyEqual(testCase, y, y_ref, ...
        'AbsTol', 1e-8);

    verifyEqual(testCase, y(1), 0, ...
        'AbsTol', 1e-10);

    verifyTrue(testCase, all(diff(y) >= -1e-10));
    verifyTrue(testCase, all(isfinite(y)));
end

%% Test 3 - punkt przegiecia

function testInflectionPoint(testCase)

    % Analityczne polozenie punktu przegiecia
    t_ref = 6 * log(3/2);

    verifyEqual(testCase, ...
        testCase.TestData.t_przeg, t_ref, ...
        'AbsTol', 0.01);

    verifyEqual(testCase, ...
        testCase.TestData.max_slope, 2/6.75, ...
        'AbsTol', 0.001);
end

%% Test 4 - zastepcze opoznienie

function testEquivalentDelay(testCase)

    verifyEqual(testCase, ...
        testCase.TestData.L, 0.683, ...
        'AbsTol', 0.01);
end

%% Test 5 - zastepcza stala czasowa

function testEquivalentTimeConstant(testCase)

    verifyEqual(testCase, ...
        testCase.TestData.Tz, 6.75, ...
        'AbsTol', 0.01);
end

%% Test 6 - nastawy Zieglera-Nicholsa

function testPIDGains(testCase)

    verifyEqual(testCase, ...
        testCase.TestData.Kp, 5.9315, ...
        'AbsTol', 0.001);

    verifyEqual(testCase, ...
        testCase.TestData.Ki, 4.3436, ...
        'AbsTol', 0.001);

    verifyEqual(testCase, ...
        testCase.TestData.Kd, 2.0250, ...
        'AbsTol', 0.001);
end

%% Test 7 - dodatnie i skonczone nastawy PID

function testPositiveGains(testCase)

    gains = [testCase.TestData.Kp, ...
             testCase.TestData.Ki, ...
             testCase.TestData.Kd];

    verifyTrue(testCase, all(isfinite(gains)));
    verifyTrue(testCase, all(gains > 0));
end

%% Test 8 - teoretyczny stan ustalony

function testSteadyState(testCase)

    verifyEqual(testCase, ...
        testCase.TestData.u_test, 1.8, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        testCase.TestData.y_ust_teor, 3.24, ...
        'AbsTol', 1e-10);
end
