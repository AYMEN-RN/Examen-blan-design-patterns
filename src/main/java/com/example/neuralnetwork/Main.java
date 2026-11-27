package com.example.neuralnetwork;

import com.example.neuralnetwork.activation.LegacyActivationAdapter;
import com.example.neuralnetwork.activation.LegacyStepActivation;
import com.example.neuralnetwork.activation.ReLUActivation;
import com.example.neuralnetwork.aop.LoggingAspect;
import com.example.neuralnetwork.config.DemoConfig;
import com.example.neuralnetwork.exception.AccessDeniedException;
import com.example.neuralnetwork.exception.AuthenticationRequiredException;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.MonitoringDecorator;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.neuron.Neuron;
import com.example.neuralnetwork.observer.Dashboard;
import com.example.neuralnetwork.security.SecurityContext;
import com.example.neuralnetwork.security.SecurityContextHolder;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;

import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.logging.Formatter;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import java.util.logging.StreamHandler;

/**
 * Demonstration executable de l'integration des sept patterns.
 *
 * <p>Le reseau est obtenu depuis le contexte Spring : les appels
 * {@code train}/{@code predict} passent donc reellement par le proxy et sont
 * interceptes par {@code LoggingAspect} et {@code SecurityAspect}. Le contexte
 * de securite est installe temporairement avec
 * {@link SecurityContextHolder#callAs} / {@code runAs} et toujours nettoye.
 *
 * <p>Execution : {@code mvn -q compile exec:java}.
 */
public final class Main {

    private static final double[][] TRAINING_INPUTS = {
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0}
    };

    private static final double[][] TRAINING_TARGETS = {
            {1.0, 0.0},
            {0.0, 1.0},
            {0.0, 0.0}
    };

    /** Reference forte : evite que le Logger JUL (reference faiblement) soit collecte. */
    private static final Logger ASPECT_LOGGER = Logger.getLogger(LoggingAspect.LOGGER_NAME);

    private Main() {
    }

    public static void main(String[] args) {
        configureLogging();
        System.out.println("=== Reseau de neurones : demonstration des 7 patterns ===");
        System.out.println("Strategy, Adapter, State, Observer, Decorator, Logging AOP, Security AOP\n");

        try (AnnotationConfigApplicationContext context =
                     new AnnotationConfigApplicationContext(DemoConfig.class)) {

            NeuralNetwork network = context.getBean(NeuralNetwork.class);
            MonitoringDecorator monitor = context.getBean(MonitoringDecorator.class);
            Dashboard dashboard = new Dashboard();
            network.subscribe(dashboard);

            printStructure(network, monitor);
            configureActivations(network);

            System.out.println("\n[STATE] predict avant entrainement :");
            try {
                network.predict(new double[]{0.2, 0.5, 0.9});
            } catch (InvalidNetworkStateException ex) {
                System.out.println("  refus attendu -> " + ex.getMessage());
            }

            System.out.println("\n[SECURITY] tentatives d'entrainement :");
            try {
                network.train(TRAINING_INPUTS, TRAINING_TARGETS);
            } catch (AuthenticationRequiredException ex) {
                System.out.println("  sans authentification -> " + ex.getMessage());
            }

            SecurityContextHolder.runAs(
                    new SecurityContext("guest", Set.of("USER")),
                    () -> {
                        try {
                            network.train(TRAINING_INPUTS, TRAINING_TARGETS);
                        } catch (AccessDeniedException ex) {
                            System.out.println("  role USER -> " + ex.getMessage());
                        }
                    });

            SecurityContextHolder.callAs(
                    new SecurityContext("alice", Set.of("DATA_SCIENTIST")),
                    () -> {
                        System.out.println("  contexte autorise -> "
                                + SecurityContextHolder.getContext().orElseThrow());
                        network.train(TRAINING_INPUTS, TRAINING_TARGETS);
                        return null;
                    });

            System.out.println("  contexte apres callAs -> " + SecurityContextHolder.getContext());
            System.out.println("  etat apres entrainement -> " + network.stateType());

            System.out.println("\n[OBSERVER] " + dashboard.report());

            System.out.println("\n[DECORATOR] prediction apres entrainement :");
            double[] prediction = network.predict(new double[]{0.2, 0.5, 0.9});
            network.predict(new double[]{1.0, 0.0, 0.0});
            System.out.println("  sortie du reseau -> " + Arrays.toString(prediction));
            System.out.println("  appels forward() observes -> " + monitor.forwardCalls());
            System.out.println("  dernieres sorties normalisees -> "
                    + Arrays.toString(monitor.lastOutputs().orElseThrow()));
            System.out.println("  neurones de la couche cachee -> " + monitor.neurons().size());

            System.out.println("\n[SECURITY] authentifie apres nettoyage -> "
                    + SecurityContextHolder.isAuthenticated());
            System.out.println("\n[SYNTHESE] Les 7 patterns ont ete exerces dans une seule execution.");
        } finally {
            SecurityContextHolder.clear();
        }
    }

    private static void printStructure(NeuralNetwork network, MonitoringDecorator monitor) {
        System.out.println("[RESEAU] couches : " + network.layers().stream()
                .map(layer -> layer.name() + "(" + layer.size() + ")")
                .toList());
        System.out.println("[RESEAU] etat initial -> " + network.stateType());
        System.out.println("[DECORATOR] couche cachee -> "
                + monitor.getClass().getSimpleName()
                + " -> " + monitor.delegate().getClass().getSimpleName());
        System.out.println("[DECORATOR] memes neurones que la couche decoree -> "
                + (monitor.neurons().size() == 5));
    }

    private static void configureActivations(NeuralNetwork network) {
        List<Neuron> hidden = network.layers().get(1).neurons();
        hidden.forEach(neuron -> neuron.setActivation(new ReLUActivation()));
        Neuron adapted = hidden.get(0);
        adapted.setActivation(new LegacyActivationAdapter(new LegacyStepActivation()));

        System.out.println("\n[STRATEGY] activation couche cachee -> "
                + hidden.stream().map(neuron -> neuron.activation().getClass().getSimpleName()).toList());
        System.out.println("[STRATEGY] activation couche sortie -> "
                + network.outputLayer().neurons().get(0).activation().getClass().getSimpleName());
        System.out.println("[ADAPTER] neurone 0 cache -> "
                + adapted.activation().getClass().getSimpleName()
                + ", legacy step(2.0) = " + adapted.activation().apply(2.0));
    }

    private static void configureLogging() {
        Logger root = Logger.getLogger("");
        root.setLevel(Level.WARNING);

        // Reference statique forte : les Logger JUL sont references faiblement
        // par le LogManager et pourraient etre collectes avant le chargement de
        // LoggingAspect (dont LOGGER_NAME est une constante compilee).
        ASPECT_LOGGER.setUseParentHandlers(false);
        ASPECT_LOGGER.setLevel(Level.INFO);

        Handler handler = new FlushingStreamHandler(System.out, new Formatter() {
            @Override
            public String format(LogRecord record) {
                return "[AOP] " + record.getLevel() + " " + record.getMessage()
                        + System.lineSeparator();
            }
        });
        handler.setLevel(Level.INFO);
        ASPECT_LOGGER.addHandler(handler);
    }

    /** {@link StreamHandler} qui force le vidage du tampon a chaque enregistrement. */
    private static final class FlushingStreamHandler extends StreamHandler {

        private FlushingStreamHandler(java.io.OutputStream out, Formatter formatter) {
            super(out, formatter);
        }

        @Override
        public synchronized void publish(LogRecord record) {
            super.publish(record);
            flush();
        }
    }
}
