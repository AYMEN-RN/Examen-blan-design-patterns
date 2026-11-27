package com.example.neuralnetwork.model;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.Layer;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.neuron.Neuron;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Reseau de neurones : suite ordonnee de {@link Layer}s.
 *
 * <p>Architecture entierement connectee entre couches consecutives : chaque
 * neurone d'une couche est relie par une {@link Connection} (poids dans
 * [0,1]) a chaque neurone de la couche suivante.
 *
 * <p><b>Phase 1 :</b> structure + propagation avant uniquement. La
 * restriction d'etat sur {@code predict} (pattern State, Phase 4) et les
 * aspects AOP (Phase 7/8) s'ajouteront sans changer ce noyau. La classe
 * n'est volontairement <b>pas {@code final}</b> pour rester proxifiable
 * (Spring AOP / CGLIB en Phase 7/8).
 */
public class NeuralNetwork {

    private final List<Layer> layers;

    /**
     * Construit un reseau a partir de couches deja creees, puis cable une
     * architecture entierement connectee entre couches consecutives.
     *
     * @param layers couches ordonnees : premiere = entree, derniere = sortie
     */
    public NeuralNetwork(List<Layer> layers) {
        Objects.requireNonNull(layers, "layers ne peut pas etre null");
        if (layers.size() < 2) {
            throw new IllegalArgumentException("Un reseau requiert au moins une couche d'entree et une de sortie");
        }
        if (!(layers.get(0) instanceof InputLayer)) {
            throw new IllegalArgumentException("La premiere couche doit etre une InputLayer");
        }
        if (!(layers.get(layers.size() - 1) instanceof OutputLayer)) {
            throw new IllegalArgumentException("La derniere couche doit etre une OutputLayer");
        }
        for (int i = 1; i < layers.size() - 1; i++) {
            if (!(layers.get(i) instanceof HiddenLayer)) {
                throw new IllegalArgumentException("Les couches intermediaires doivent etre des HiddenLayer");
            }
        }
        List<Layer> copy = new ArrayList<>(layers);
        for (Layer layer : copy) {
            Objects.requireNonNull(layer, "aucune couche ne peut etre null");
        }
        this.layers = Collections.unmodifiableList(copy);
        wireConsecutiveLayers();
    }

    /**
     * Fabrique un reseau entierement connecte.
     *
     * @param sizes tailles des couches ; ex. {@code fullyConnected(3, 5, 2)}
     *              = 3 entrees, 5 caches, 2 sorties ; exige {@code sizes.length >= 2}
     * @return reseau cable, poids initiaux {@link Connection#DEFAULT_WEIGHT}, biais 0
     */
    public static NeuralNetwork fullyConnected(int... sizes) {
        Objects.requireNonNull(sizes, "sizes ne peut pas etre null");
        if (sizes.length < 2) {
            throw new IllegalArgumentException("Fournir au moins 2 tailles (entree, sortie)");
        }
        List<Layer> built = new ArrayList<>(sizes.length);
        built.add(new InputLayer("input", requirePositive(sizes[0], 0)));
        for (int i = 1; i < sizes.length - 1; i++) {
            built.add(new HiddenLayer("hidden-" + i, requirePositive(sizes[i], i)));
        }
        built.add(new OutputLayer("output", requirePositive(sizes[sizes.length - 1], sizes.length - 1)));
        return new NeuralNetwork(built);
    }

    private static int requirePositive(int value, int index) {
        if (value < 1) {
            throw new IllegalArgumentException("Taille de couche >= 1 requise (index " + index + ") : " + value);
        }
        return value;
    }

    /** Cable chaque neurone vers tous les neurones de la couche suivante. */
    private void wireConsecutiveLayers() {
        for (int i = 0; i < layers.size() - 1; i++) {
            Layer previous = layers.get(i);
            Layer current = layers.get(i + 1);
            for (Neuron source : previous.neurons()) {
                for (Neuron destination : current.neurons()) {
                    new Connection(source, destination, Connection.DEFAULT_WEIGHT);
                }
            }
        }
    }

    /** @return couches ordonnees (lecture seule) */
    public List<Layer> layers() {
        return layers;
    }

    /** @return couche d'entree */
    public InputLayer inputLayer() {
        return (InputLayer) layers.get(0);
    }

    /** @return couche de sortie */
    public OutputLayer outputLayer() {
        return (OutputLayer) layers.get(layers.size() - 1);
    }

    /**
     * Propagation avant : applique l'entree, propage couche par couche.
     *
     * @param input vecteur de taille {@link InputLayer#size()} ; valeurs finies
     * @return sortie du reseau (tableau de taille {@link OutputLayer#size()})
     * @throws InvalidInputException si null, mauvaise dimension, valeur non finie
     */
    public double[] predict(double[] input) {
        Objects.requireNonNull(input, "input ne peut pas etre null");
        InputLayer inputLayer = inputLayer();
        if (input.length != inputLayer.size()) {
            throw new InvalidInputException(
                    "Dimension d'entree invalide : " + input.length + " (attendu " + inputLayer.size() + ")");
        }
        inputLayer.setInputs(input);
        double[] current = inputLayer.forward();
        for (int i = 1; i < layers.size(); i++) {
            current = layers.get(i).forward();
        }
        return current;
    }
}
