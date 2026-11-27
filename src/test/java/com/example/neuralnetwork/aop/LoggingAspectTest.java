package com.example.neuralnetwork.aop;

import com.example.neuralnetwork.config.AopConfig;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.observer.NetworkObserver;
import com.example.neuralnetwork.security.SecurityContext;
import com.example.neuralnetwork.security.SecurityContextHolder;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.aop.framework.Advised;
import org.springframework.aop.support.AopUtils;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;

import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 7 : verification que le bean {@link NeuralNetwork} est bien un proxy
 * Spring/CGLIB, que les methodes metier sont interceptees, que les informations
 * attendues sont journalisees, que la duree est mesuree, que les exceptions sont
 * relancees et que les resultats metier sont inchanges.
 */
class LoggingAspectTest {

    private static final Pattern DURATION = Pattern.compile("duration=(\\d+)ns");

    private AnnotationConfigApplicationContext context;
    private NeuralNetwork network;
    private TestLogHandler handler;
    private Logger logger;
    private Level previousLevel;
    private boolean previousUseParentHandlers;

    @BeforeEach
    void setUp() {
        logger = Logger.getLogger(LoggingAspect.LOGGER_NAME);
        previousLevel = logger.getLevel();
        previousUseParentHandlers = logger.getUseParentHandlers();
        logger.setLevel(Level.ALL);
        logger.setUseParentHandlers(false);
        handler = new TestLogHandler();
        handler.setLevel(Level.ALL);
        logger.addHandler(handler);

        // Phase 8 : train()/fit() sont @Secured ; les tests de logging passent
        // par le proxy Spring et doivent donc installer un contexte autorise.
        SecurityContextHolder.clear();
        SecurityContextHolder.setContext(new SecurityContext("logging-test", Set.of("ADMIN")));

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

    private static String onlyMessage(TestLogHandler handler) {
        List<LogRecord> records = handler.records();
        assertEquals(1, records.size(), "un seul appel metier journalise attendu");
        return records.get(0).getMessage();
    }

    // ---------- proxy Spring ----------

    @Test
    void networkBeanIsARealCglibProxy() throws Exception {
        assertTrue(AopUtils.isAopProxy(network), "le bean doit etre un proxy Spring");
        assertTrue(AopUtils.isCglibProxy(network), "NeuralNetwork n'a pas d'interface : proxy CGLIB attendu");
        assertNotSame(NeuralNetwork.class, network.getClass());

        Object target = ((Advised) network).getTargetSource().getTarget();
        assertInstanceOf(NeuralNetwork.class, target);
        assertNotSame(network, target);

        assertTrue(handler.messages().isEmpty(),
                "le constructeur du bean n'est pas un point de jonction Spring AOP");
    }

    @Test
    void classAndBusinessMethodsAreProxyable() throws Exception {
        assertFalse(Modifier.isFinal(NeuralNetwork.class.getModifiers()),
                "une classe final ne serait pas proxifiable par CGLIB");
        assertFalse(Modifier.isFinal(NeuralNetwork.class
                .getMethod("train", double[][].class, double[][].class).getModifiers()));
        assertFalse(Modifier.isFinal(NeuralNetwork.class
                .getMethod("fit", double[][].class, double[][].class).getModifiers()));
        assertFalse(Modifier.isFinal(NeuralNetwork.class
                .getMethod("predict", double[].class).getModifiers()));
    }

    // ---------- interception et contenu des logs ----------

    @Test
    void logsTrainWithClassMethodArgumentsDurationAndSuccess() {
        network.train(inputs(), targets());

        LogRecord record = handler.records().get(0);
        String message = record.getMessage();
        assertEquals(Level.INFO, record.getLevel());
        assertTrue(message.startsWith("SUCCESS "), message);
        assertTrue(message.contains("NeuralNetwork#train"), message);
        assertTrue(message.contains("args=[[[1.0, 1.0]], [[0.0]]]"), message);
        assertTrue(message.contains("duration="), message);
        assertTrue(message.contains("result=null"), message);
        assertEquals(NetworkStateType.TRAINED, network.stateType());
    }

    @Test
    void logsFitWithMethodName() {
        network.fit(inputs(), targets());

        String message = onlyMessage(handler);
        assertTrue(message.startsWith("SUCCESS "), message);
        assertTrue(message.contains("NeuralNetwork#fit"), message);
    }

    @Test
    void logsPredictArgumentsAndResult() {
        network.train(inputs(), targets());
        handler.clear();

        double[] result = network.predict(new double[]{1.0, 1.0});

        assertArrayEquals(new double[]{1.0}, result, 1e-12);
        String message = onlyMessage(handler);
        assertTrue(message.contains("NeuralNetwork#predict"), message);
        assertTrue(message.contains("args=[[1.0, 1.0]]"), message);
        assertTrue(message.contains("result=[1.0]"), message);
    }

    @Test
    void measuresExecutionDuration() {
        network.train(inputs(), targets());

        String message = onlyMessage(handler);
        Matcher matcher = DURATION.matcher(message);
        assertTrue(matcher.find(), "duree absente du log : " + message);
        assertTrue(Long.parseLong(matcher.group(1)) >= 0L);
    }

    // ---------- exceptions ----------

    @Test
    void logsFailureAndRethrowsTheOriginalException() {
        InvalidNetworkStateException exception = assertThrows(InvalidNetworkStateException.class,
                () -> network.predict(new double[]{1.0, 1.0}));

        assertTrue(exception.getMessage().contains("predict interdit"), exception.getMessage());

        LogRecord record = handler.records().get(0);
        String message = record.getMessage();
        assertEquals(Level.WARNING, record.getLevel());
        assertTrue(message.startsWith("FAILURE "), message);
        assertTrue(message.contains("NeuralNetwork#predict"), message);
        assertTrue(message.contains("exception=" + InvalidNetworkStateException.class.getName()), message);
        assertTrue(message.contains("predict interdit"), message);
        assertTrue(DURATION.matcher(message).find(), message);
        assertEquals(NetworkStateType.CONSTRUCTION, network.stateType(),
                "l'echec journalise ne doit pas modifier l'etat metier");

        assertDoesNotThrow(() -> network.train(inputs(), targets()),
                "une exception metier journalisee ne doit pas empecher la suite");
    }

    // ---------- resultats metier inchanges ----------

    @Test
    void loggingDoesNotAlterBusinessResults() throws Exception {
        network.train(inputs(), targets());
        NeuralNetwork target = (NeuralNetwork) ((Advised) network).getTargetSource().getTarget();

        double[] viaProxy = network.predict(new double[]{1.0, 1.0});
        double[] directlyOnTarget = target.predict(new double[]{1.0, 1.0});

        assertArrayEquals(directlyOnTarget, viaProxy, 0.0,
                "le proxy doit renvoyer exactement le resultat de la cible");
        assertArrayEquals(new double[]{1.0}, viaProxy, 0.0);
    }

    // ---------- perimetre volontairement limite ----------

    @Test
    void gettersAndConfigurationMethodsAreNotLogged() {
        handler.clear();

        network.stateType();
        network.state();
        network.layers();
        network.inputLayer();
        network.outputLayer();
        network.observers();

        NetworkObserver observer = event -> {
        };
        network.subscribe(observer);
        network.unsubscribe(observer);

        assertTrue(handler.messages().isEmpty(),
                "getters et methodes de configuration ne sont pas journalises");
    }

    @Test
    void internalCallsAreNotLogged() {
        network.train(inputs(), targets());

        String message = onlyMessage(handler);
        assertFalse(message.contains("runTraining"), message);
        assertFalse(message.contains("doTraining"), message);
        assertFalse(message.contains("transitionTo"), message);
        assertFalse(message.contains("validateTrainingData"), message);

        handler.clear();
        network.predict(new double[]{1.0, 1.0});
        String predictMessage = onlyMessage(handler);
        assertFalse(predictMessage.contains("forward"),
                "les couches ne sont pas des beans Spring : forward() n'est pas conseille");
    }

    @Test
    void onlyCallsThroughTheProxyAreIntercepted() {
        handler.clear();
        NeuralNetwork raw = NeuralNetwork.fullyConnected(2, 2, 1);

        raw.train(inputs(), targets());
        raw.predict(new double[]{1.0, 1.0});

        assertTrue(handler.messages().isEmpty(),
                "sans proxy Spring, aucune interception : les tests doivent utiliser le bean du contexte");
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
            // rien a vider
        }

        @Override
        public void close() {
            // rien a fermer
        }
    }
}
