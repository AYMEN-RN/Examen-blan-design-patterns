package com.example.neuralnetwork.aop;

import com.example.neuralnetwork.config.AopConfig;
import com.example.neuralnetwork.exception.AccessDeniedException;
import com.example.neuralnetwork.exception.AuthenticationRequiredException;
import com.example.neuralnetwork.exception.NeuralNetworkException;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.security.Secured;
import com.example.neuralnetwork.security.SecurityContext;
import com.example.neuralnetwork.security.SecurityContextHolder;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.aop.support.AopUtils;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 8 : annotation {@link Secured}, verification par {@link SecurityAspect}
 * a travers un vrai proxy Spring, exceptions explicites, acces non annote,
 * nettoyage du contexte et coexistence avec {@link LoggingAspect}.
 */
class SecurityAspectTest {

    private AnnotationConfigApplicationContext context;
    private NeuralNetwork network;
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

        context = new AnnotationConfigApplicationContext(AopConfig.class);
        network = context.getBean(NeuralNetwork.class);
    }

    @AfterEach
    void tearDown() {
        SecurityContextHolder.clear();
        if (context != null) {
            context.close();
        }
        logger.removeHandler(handler);
        logger.setLevel(previousLevel);
        logger.setUseParentHandlers(previousUseParentHandlers);
    }

    private static double[][] inputs() {
        return new double[][]{{1.0, 1.0}};
    }

    private static double[][] targets() {
        return new double[][]{{0.0}};
    }

    private static SecurityContext user(String... roles) {
        return new SecurityContext("alice", Arrays.asList(roles));
    }

    private static void authenticate(String... roles) {
        SecurityContextHolder.setContext(user(roles));
    }

    private static String onlyMessage(TestLogHandler handler) {
        List<LogRecord> records = handler.records();
        assertEquals(1, records.size(), "un seul log attendu");
        return records.get(0).getMessage();
    }

    // ---------- annotation ----------

    @Test
    void securedIsARuntimeMethodAnnotationWithDeclaredRoles() throws Exception {
        Method train = NeuralNetwork.class.getMethod("train", double[][].class, double[][].class);
        Secured secured = train.getAnnotation(Secured.class);
        assertNotNull(secured, "train() doit etre annote @Secured");
        assertArrayEquals(new String[]{"ADMIN", "DATA_SCIENTIST"}, secured.roles());

        assertNotNull(NeuralNetwork.class
                .getMethod("fit", double[][].class, double[][].class)
                .getAnnotation(Secured.class), "fit() doit aussi etre securise");
        assertNull(NeuralNetwork.class
                .getMethod("predict", double[].class)
                .getAnnotation(Secured.class), "predict() reste volontairement non annote");

        Retention retention = Secured.class.getAnnotation(Retention.class);
        assertEquals(RetentionPolicy.RUNTIME, retention.value());
        Target target = Secured.class.getAnnotation(Target.class);
        assertArrayEquals(new ElementType[]{ElementType.METHOD}, target.value());
    }

    // ---------- refus ----------

    @Test
    void rejectsCallWithoutAuthenticatedUser() {
        AuthenticationRequiredException exception = assertThrows(
                AuthenticationRequiredException.class,
                () -> network.train(inputs(), targets()));

        assertInstanceOf(NeuralNetworkException.class, exception);
        assertTrue(exception.getMessage().contains("authentifie"), exception.getMessage());
        assertEquals(NetworkStateType.CONSTRUCTION, network.stateType(),
                "la methode ne doit pas s'executer sans authentification");
    }

    @Test
    void rejectsAuthenticatedUserWithoutAllowedRole() {
        authenticate("USER");

        AccessDeniedException exception = assertThrows(
                AccessDeniedException.class,
                () -> network.train(inputs(), targets()));

        assertInstanceOf(NeuralNetworkException.class, exception);
        assertTrue(exception.getMessage().contains("Acces refuse"), exception.getMessage());
        assertTrue(exception.getMessage().contains("USER"), exception.getMessage());
        assertTrue(exception.getMessage().contains("ADMIN"), exception.getMessage());
        assertTrue(exception.getMessage().contains("DATA_SCIENTIST"), exception.getMessage());
        assertEquals(NetworkStateType.CONSTRUCTION, network.stateType(),
                "la methode ne doit pas s'executer avec un role non autorise");
    }

    @Test
    void rejectsSecuredFitWithoutAuthorization() {
        assertThrows(AuthenticationRequiredException.class,
                () -> network.fit(inputs(), targets()));
        assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());

        authenticate("ADMIN");
        assertDoesNotThrow(() -> network.fit(inputs(), targets()));
        assertEquals(NetworkStateType.TRAINED, network.stateType());
    }

    // ---------- acces autorises ----------

    @Test
    void allowsAdminRole() {
        authenticate("ADMIN");

        assertDoesNotThrow(() -> network.train(inputs(), targets()));
        assertEquals(NetworkStateType.TRAINED, network.stateType());
    }

    @Test
    void allowsDataScientistRole() {
        authenticate("DATA_SCIENTIST");

        assertDoesNotThrow(() -> network.train(inputs(), targets()));
        assertEquals(NetworkStateType.TRAINED, network.stateType());
    }

    @Test
    void allowsUserWithSeveralRoles() {
        authenticate("USER", "DATA_SCIENTIST");

        assertDoesNotThrow(() -> network.train(inputs(), targets()));
        assertEquals(NetworkStateType.TRAINED, network.stateType());
    }

    // ---------- methode non annotee ----------

    @Test
    void unannotatedPredictIsAccessibleWithoutAuthentication() {
        authenticate("ADMIN");
        network.train(inputs(), targets());
        SecurityContextHolder.clear();
        assertTrue(SecurityContextHolder.getContext().isEmpty());

        double[] result = assertDoesNotThrow(() -> network.predict(new double[]{1.0, 1.0}));

        assertArrayEquals(new double[]{1.0}, result, 1e-12);
    }

    // ---------- proxy et limites ----------

    @Test
    void proxyIsInterceptedButRawObjectBypassesSecurity() {
        assertTrue(AopUtils.isAopProxy(network));
        assertTrue(AopUtils.isCglibProxy(network));

        assertThrows(AuthenticationRequiredException.class,
                () -> network.train(inputs(), targets()));

        NeuralNetwork raw = NeuralNetwork.fullyConnected(2, 2, 1);
        assertDoesNotThrow(() -> raw.train(inputs(), targets()));
        assertEquals(NetworkStateType.TRAINED, raw.stateType(),
                "hors proxy Spring, l'annotation n'a aucun effet (limite documentee)");
    }

    // ---------- coexistence avec LoggingAspect et ordre ----------

    @Test
    void loggingWrapsSecurityAndLogsAllowedAndDeniedCalls() {
        authenticate("ADMIN");
        network.train(inputs(), targets());
        String success = onlyMessage(handler);
        assertTrue(success.contains("SUCCESS NeuralNetwork#train"), success);

        handler.clear();
        SecurityContextHolder.clear();
        assertThrows(AuthenticationRequiredException.class,
                () -> network.train(inputs(), targets()));
        String unauthenticated = onlyMessage(handler);
        assertTrue(unauthenticated.contains("FAILURE NeuralNetwork#train"), unauthenticated);
        assertTrue(unauthenticated.contains("AuthenticationRequiredException"), unauthenticated);

        handler.clear();
        authenticate("USER");
        assertThrows(AccessDeniedException.class,
                () -> network.train(inputs(), targets()));
        String denied = onlyMessage(handler);
        assertTrue(denied.contains("FAILURE NeuralNetwork#train"), denied);
        assertTrue(denied.contains("AccessDeniedException"), denied);
    }

    // ---------- utilitaire de capture JUL ----------

    private static final class TestLogHandler extends Handler {

        private final List<LogRecord> records = new ArrayList<>();

        @Override
        public synchronized void publish(LogRecord record) {
            records.add(record);
        }

        public synchronized List<LogRecord> records() {
            return List.copyOf(records);
        }

        public synchronized List<String> messages() {
            return records.stream().map(LogRecord::getMessage).toList();
        }

        public synchronized void clear() {
            records.clear();
        }

        @Override
        public void flush() {
        }

        @Override
        public void close() {
        }
    }
}
