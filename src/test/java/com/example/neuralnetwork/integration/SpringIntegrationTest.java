package com.example.neuralnetwork.integration;

import com.example.neuralnetwork.aop.LoggingAspect;
import com.example.neuralnetwork.config.AopConfig;
import com.example.neuralnetwork.config.DemoConfig;
import com.example.neuralnetwork.exception.AccessDeniedException;
import com.example.neuralnetwork.exception.AuthenticationRequiredException;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.MonitoringDecorator;
import com.example.neuralnetwork.layer.NormalizationDecorator;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.observer.Dashboard;
import com.example.neuralnetwork.security.SecurityContext;
import com.example.neuralnetwork.security.SecurityContextHolder;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.aop.support.AopUtils;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;

import java.util.List;
import java.util.Set;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests d'integration Spring : les sept patterns exerces ensemble a travers un
 * vrai proxy CGLIB (State, Observer, Decorator, Strategy, Adapter, Logging AOP,
 * Security AOP).
 */
class SpringIntegrationTest {

    private static final double[][] INPUTS = {
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0}
    };

    private static final double[][] TARGETS = {
            {1.0, 0.0},
            {0.0, 1.0},
            {0.0, 0.0}
    };

    private TestLogHandler handler;
    private Logger logger;
    private Level previousLevel;
    private boolean previousUseParentHandlers;

    @BeforeEach
    void setUp() {
        SecurityContextHolder.clear();
        logger = Logger.getLogger(LoggingAspect.LOGGER_NAME);
        previousLevel = logger.getLevel();
        previousUseParentHandlers = logger.getUseParentHandlers();
        logger.setLevel(Level.ALL);
        logger.setUseParentHandlers(false);
        handler = new TestLogHandler();
        handler.setLevel(Level.ALL);
        logger.addHandler(handler);
    }

    @AfterEach
    void tearDown() {
        SecurityContextHolder.clear();
        logger.removeHandler(handler);
        logger.setLevel(previousLevel);
        logger.setUseParentHandlers(previousUseParentHandlers);
    }

    @Test
    void demoScenarioExercisesAllSevenPatternsThroughTheProxy() {
        try (AnnotationConfigApplicationContext context =
                     new AnnotationConfigApplicationContext(DemoConfig.class)) {

            NeuralNetwork network = context.getBean(NeuralNetwork.class);
            MonitoringDecorator monitor = context.getBean(MonitoringDecorator.class);
            Dashboard dashboard = new Dashboard();
            network.subscribe(dashboard);

            // Proxies Spring reels.
            assertTrue(AopUtils.isAopProxy(network));
            assertTrue(AopUtils.isCglibProxy(network));

            // Reseau 3-5-2 et couche cachee decoree (Normalization -> Monitoring).
            assertEquals(3, network.inputLayer().size());
            assertEquals(5, network.layers().get(1).size());
            assertEquals(2, network.outputLayer().size());
            assertSame(monitor, network.layers().get(1));
            assertInstanceOf(NormalizationDecorator.class, monitor.delegate());
            assertEquals(5, monitor.neurons().size());

            // State : predict refuse avant entrainement, sans evenement.
            assertThrows(InvalidNetworkStateException.class,
                    () -> network.predict(new double[]{0.2, 0.5, 0.9}));
            assertEquals(0, dashboard.eventCount());
            assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());

            // Security : sans authentification.
            assertThrows(AuthenticationRequiredException.class,
                    () -> network.train(INPUTS, TARGETS));
            assertFalse(SecurityContextHolder.isAuthenticated());
            assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());
            assertTrue(handler.messages().stream()
                            .anyMatch(message -> message.startsWith("FAILURE NeuralNetwork#train")
                                    && message.contains("AuthenticationRequiredException")),
                    "le refus doit etre journalise en FAILURE");

            // Security : role non autorise, avec nettoyage garanti par runAs.
            assertThrows(AccessDeniedException.class,
                    () -> SecurityContextHolder.runAs(
                            new SecurityContext("guest", Set.of("USER")),
                            () -> network.train(INPUTS, TARGETS)));
            assertFalse(SecurityContextHolder.isAuthenticated());
            assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());

            // Security + State + Observer : acces autorise via callAs.
            SecurityContextHolder.callAs(
                    new SecurityContext("alice", Set.of("DATA_SCIENTIST")),
                    () -> {
                        network.train(INPUTS, TARGETS);
                        return null;
                    });

            assertFalse(SecurityContextHolder.isAuthenticated(), "callAs doit nettoyer le contexte");
            assertEquals(NetworkStateType.TRAINED, network.stateType());
            assertEquals(2, dashboard.eventCount());
            assertEquals(NetworkStateType.TRAINING, dashboard.history().get(0).current());
            assertEquals(NetworkStateType.TRAINED, dashboard.history().get(1).current());

            // Decorator + propagation apres entrainement.
            double[] prediction = network.predict(new double[]{0.2, 0.5, 0.9});
            assertEquals(2, prediction.length);
            assertEquals(1, monitor.forwardCalls());
            double[] normalized = monitor.lastOutputs().orElseThrow();
            double norm = 0.0;
            for (double value : normalized) {
                norm = Math.hypot(norm, value);
            }
            assertEquals(1.0, norm, 1e-12, "sorties cachees normalisees L2");

            // Logging : succes et echecs captures ensemble.
            List<String> messages = handler.messages();
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("SUCCESS NeuralNetwork#train")), messages.toString());
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("SUCCESS NeuralNetwork#predict")), messages.toString());
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("FAILURE NeuralNetwork#train")
                    && m.contains("AccessDeniedException")), messages.toString());
            assertEquals(1, messages.stream().filter(m -> m.startsWith("SUCCESS NeuralNetwork#train")).count());
        }
    }

    @Test
    void securityContextDoesNotLeakBetweenCalls() {
        try (AnnotationConfigApplicationContext context =
                     new AnnotationConfigApplicationContext(AopConfig.class)) {

            NeuralNetwork network = context.getBean(NeuralNetwork.class);

            assertThrows(AccessDeniedException.class,
                    () -> SecurityContextHolder.runAs(
                            new SecurityContext("guest", Set.of("USER")),
                            () -> network.train(new double[][]{{1.0, 0.0}}, new double[][]{{0.0}})));

            assertFalse(SecurityContextHolder.isAuthenticated());
            // Si le contexte USER avait fuite, on aurait AccessDeniedException
            // au lieu de AuthenticationRequiredException.
            assertThrows(AuthenticationRequiredException.class,
                    () -> network.train(new double[][]{{1.0, 0.0}}, new double[][]{{0.0}}));
            assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());

            SecurityContextHolder.callAs(
                    new SecurityContext("alice", Set.of("ADMIN")),
                    () -> {
                        network.fit(new double[][]{{1.0, 0.0}}, new double[][]{{0.0}});
                        return null;
                    });

            assertFalse(SecurityContextHolder.isAuthenticated());
            assertEquals(NetworkStateType.TRAINED, network.stateType());
        }
    }

    @Test
    void allowedCallWithoutObserverStillWorksAndIsLogged() {
        try (AnnotationConfigApplicationContext context =
                     new AnnotationConfigApplicationContext(AopConfig.class)) {

            NeuralNetwork network = context.getBean(NeuralNetwork.class);
            assertThrows(InvalidNetworkStateException.class, () -> network.predict(new double[]{1.0, 0.0}));
            assertEquals(0, network.observers().size());

            SecurityContextHolder.callAs(
                    new SecurityContext("bob", Set.of("ADMIN")),
                    () -> {
                        network.train(new double[][]{{1.0, 0.0}}, new double[][]{{1.0}});
                        return null;
                    });

            // 2-2-1, poids 0.5, activations identite : 0.5 -> 0.5
            assertArrayEquals(new double[]{0.5}, network.predict(new double[]{1.0, 0.0}), 1e-12);
            assertEquals(NetworkStateType.TRAINED, network.stateType());
            assertFalse(SecurityContextHolder.isAuthenticated());
        }
    }

    // ---------- capture JUL ----------

    private static final class TestLogHandler extends Handler {

        private final List<LogRecord> records = new java.util.ArrayList<>();

        @Override
        public synchronized void publish(LogRecord record) {
            records.add(record);
        }

        public synchronized List<String> messages() {
            return records.stream().map(LogRecord::getMessage).toList();
        }

        @Override
        public void flush() {
        }

        @Override
        public void close() {
        }
    }
}
