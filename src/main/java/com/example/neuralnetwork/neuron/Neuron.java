package com.example.neuralnetwork.neuron;

import com.example.neuralnetwork.activation.ActivationFunction;
import com.example.neuralnetwork.activation.IdentityActivation;
import com.example.neuralnetwork.connection.Connection;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Neurone artificiel.
 *
 * <p>Possede un <b>biais</b> {@code b}, une <b>fonction d'activation</b>
 * (abstraction {@link ActivationFunction}) et des <b>connexions</b> entrantes
 * et sortantes.
 *
 * <p>Calcul d'un neurone (propagation avant) :
 * <pre>S = somme_i( Xi * Wi ) + b ;  sortie = activation(S)</pre>
 * ou {@code Xi} est la sortie de la source de chaque connexion entrante et
 * {@code Wi} le poids de cette connexion.
 *
 * <p>Un neurone sans connexion entrante (typiquement couche d'entree) ne
 * calcule pas d'activation : sa sortie est fournie explicitement
 * ({@link #setOutput(double)}) par la couche.
 */
public class Neuron {

    private final String id;
    private double bias;
    private ActivationFunction activation;
    private double output;

    private final List<Connection> incoming = new ArrayList<>();
    private final List<Connection> outgoing = new ArrayList<>();

    /**
     * @param id identifiant stable du neurone (non null)
     */
    public Neuron(String id) {
        this(id, 0.0, new IdentityActivation());
    }

    /**
     * @param id         identifiant stable
     * @param bias       biais initial
     * @param activation fonction d'activation (non null)
     */
    public Neuron(String id, double bias, ActivationFunction activation) {
        this.id = Objects.requireNonNull(id, "id ne peut pas etre null");
        this.activation = Objects.requireNonNull(activation, "activation ne peut pas etre null");
        this.bias = bias;
        this.output = 0.0;
    }

    /** @return identifiant du neurone */
    public String id() {
        return id;
    }

    /** @return biais courant */
    public double bias() {
        return bias;
    }

    /** @param bias nouveau biais */
    public void setBias(double bias) {
        this.bias = bias;
    }

    /** @return fonction d'activation courante */
    public ActivationFunction activation() {
        return activation;
    }

    /** @param activation nouvelle fonction d'activation (non null) */
    public void setActivation(ActivationFunction activation) {
        this.activation = Objects.requireNonNull(activation, "activation ne peut pas etre null");
    }

    /** @return sortie courante du neurone */
    public double output() {
        return output;
    }

    /**
     * Fixe directement la sortie (utilise pour la couche d'entree, ou
     * par un decorateur de couche pour renormaliser une sortie).
     *
     * @param output nouvelle sortie
     */
    public void setOutput(double output) {
        this.output = output;
    }

    /** @return connexions entrantes (lecture seule) */
    public List<Connection> incomingConnections() {
        return Collections.unmodifiableList(incoming);
    }

    /** @return connexions sortantes (lecture seule) */
    public List<Connection> outgoingConnections() {
        return Collections.unmodifiableList(outgoing);
    }

    /**
     * Enregistre une connexion entrante. Appele automatiquement par
     * {@link Connection} ; ne pas utiliser directement.
     */
    public void addIncoming(Connection connection) {
        incoming.add(Objects.requireNonNull(connection, "connection ne peut pas etre null"));
    }

    /**
     * Enregistre une connexion sortante. Appele automatiquement par
     * {@link Connection} ; ne pas utiliser directement.
     */
    public void addOutgoing(Connection connection) {
        outgoing.add(Objects.requireNonNull(connection, "connection ne peut pas etre null"));
    }

    /**
     * Calcule la somme ponderee {@code S = somme_i(Xi * Wi) + b} sans
     * appliquer l'activation. Utile pour les tests et la mise au point.
     *
     * @return somme ponderee + biais
     */
    public double weightedSum() {
        double sum = bias;
        for (Connection c : incoming) {
            sum += c.source().output() * c.weight();
        }
        return sum;
    }

    /**
     * Propagation avant : calcule la sortie a partir des sorties des sources
     * des connexions entrantes, ajoute le biais, applique l'activation.
     *
     * @return la sortie calculee (aussi stockee dans {@link #output()})
     */
    public double propagate() {
        double output = activation.apply(weightedSum());
        this.output = output;
        return output;
    }

    @Override
    public String toString() {
        return "Neuron{id=" + id + ", bias=" + bias + ", output=" + output + "}";
    }
}
