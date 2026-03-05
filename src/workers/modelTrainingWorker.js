import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

console.log('Model training worker initialized');
let _globalCtx = {};
let _model = {};
const WEIGHTS = {
    category: 0.4,
    color: 0.3,
    price: 0.2,
    age: 0.1
}

function normalizeValue(value, minValue, maxValue) {
    return (value - minValue) / (maxValue - minValue);
}

function makeContext(products, users) {
    const ages = users.map(user => user.age);
    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    const prices = products.map(product => product.price);
    const minPrice = Math.min(...prices);
    const maxPrice = Math.max(...prices);

    const colors = [...new Set(products.map(product => product.color))];
    const colorsIndex = Object.fromEntries(
        colors.map((color, index) => {
            return [color, index];
        })
    );

    const categories = [...new Set(products.map(product => product.category))];
    const categoriesIndex = Object.fromEntries(
        categories.map((category, index) => { 
            return [category, index]; 
        })
    );

    
    const midAge = (maxAge + minAge) / 2;
    const ageSums = {};
    const ageCounts = {};

    users.forEach(user => {
        user.purchases.forEach(purchase => {
            const age = user.age;
            ageSums[purchase.name] = (ageSums[purchase.name] || 0) + age;
            ageCounts[purchase.name] = (ageCounts[purchase.name] || 0) + 1;
        });
    });

    const productAvgAgeNormalized = Object.fromEntries(
        products.map(product => {
            const avg = ageCounts[product.name] ? 
            ageSums[product.name] / ageCounts[product.name] : 
            midAge;
            return [product.name, normalizeValue(avg, minAge, maxAge)];
        })
    );
    return {
        products,
        users,
        colorsIndex,
        categoriesIndex,
        minAge,
        maxAge,
        minPrice,
        maxPrice,
        numCategories: categories.length,
        numColors: colors.length,
        productAvgAgeNormalized,
        dimensions: 2 + categories.length + colors.length, // price, age, categories, colors
    };
    
}

const oneHotWeighted = (index, length, weight) => tf.oneHot(index, length).cast('float32').mul(weight);
    
function encodeProducts(product, context) {
    const price = tf.tensor1d([
        normalizeValue(product.price, context.minPrice, context.maxPrice) * WEIGHTS.price
    ]);

    const age = tf.tensor1d([
        (
            context.productAvgAgeNormalized[product.name] && 0.5
        ) * WEIGHTS.age]
    );

    const category = oneHotWeighted(
        context.categoriesIndex[product.category], 
        context.numCategories, 
        WEIGHTS.category);

    const color = oneHotWeighted(context.colorsIndex[product.color], 
        context.numColors, 
        WEIGHTS.color);

    return tf.concat1d(
        [price, age, category, color]
    )

    
}

function encodeUser(user, context){
    if (user.purchases.length) {
        return tf.stack(
            user.purchases.map(
                product => encodeProducts(product, context)
            )
        )
        .mean(0)
        .reshape([
            1,
            context.dimensions
        ])
    }
    return tf.concat1d(
        [
            tf.zeros([1]), // preço ignorado
            tf.tensor1d([
                normalizeValue(user.age, context.minAge, context.maxAge) * WEIGHTS.age
            ]),
            tf.zeros([context.numCategories]),
            tf.zeros([context.numColors]),
        ]
    ).reshape([1, context.dimensions])
}

function createTrainingData(context) {
    const inputs = [];
    const labels = [];
    context.users
        .filter(u => u.purchases.length)
        .forEach(user => {
            const userVector = encodeUser(user, context).dataSync()
            context.products.forEach(product => {
                const productVector = encodeProducts(product, context).dataSync()

                const label = user.purchases.some(purchase => purchase.name === product.name ? 1 : 0)

                inputs.push([...userVector, ...productVector]);
                labels.push(label)

            })
     })
    return {
        xs: tf.tensor2d(inputs),
        ys: tf.tensor2d(labels, [labels.length, 1]),
        inputDimension: context.dimensions * 2 // 2 = userVector + productVector
    }
}

async function configureNeuralNetAndTrain(trainData) {
    const model = tf.sequential()
    
    model.add(
        tf.layers.dense({
            inputShape:[trainData.inputDimension],
            units: 128,
            activation: 'relu'
        })
    )

    model.add(
        tf.layers.dense({
            units: 64,
            activation: 'relu'
        })
    )

    model.add(
        tf.layers.dense({
            units: 32,
            activation: 'relu'
        })
    )

    model.add(
        tf.layers.dense({ units: 1, activation: 'sigmoid'})
    )

    model.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']

    })

    await model.fit(trainData.xs, trainData.ys, {
        epochs: 100,
        batchSize: 32,
        suffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                postMessage({
                    type: workerEvents.trainingLog,
                    epoch: epoch,
                    loss: logs.loss,
                    accuracy: logs.acc
                });
            }
        }
    })
    return model
}

async function trainModel({ users }) {
    console.log('Training model with users:', users)

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });

    const products = await (await fetch('/data/products.json')).json();
    console.log('products:', products);
    const context = makeContext(products, users);
    const productVectors = context.productVectors = products.map(product => {
        return {
            name: product.name,
            meta: {...product},
            vector: encodeProducts(product, context).dataSync()
        }
    });


    _globalCtx = context

    const trainData = createTrainingData(context)
    _model = await configureNeuralNetAndTrain(trainData);

    postMessage({
        type: workerEvents.trainingLog,
        epoch: 1,
        loss: 1,
        accuracy: 1
    });

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
    postMessage({ type: workerEvents.trainingComplete });


}
function recommend(user, ctx) {
    if (!_model) return
    const context = _globalCtx
    console.log('will recommend for user:', user)
    // postMessage({
    //     type: workerEvents.recommend,
    //     user,
    //     recommendations: []
    // });
    const userTensor = encodeUser(user, context).dataSync()
    const inputs = context.productVectors.map(({vector}) => {
        return[ ...userTensor, ...vector]
    })
    debugger

    const inputTensor = tf.tensor2d(inputs)
    const predictions = _model.predict(inputTensor)

    const scores = predictions.dataSync()
    const recommendations = context.productVectors.map((item, index) => {
        return {
            ...item.meta,
            name: item.name,
            score: scores[index]
        }
    })

    const sortedItems = recommendations.sort((a,b) => b.score - a.score)
    postMessage({ 
        type: workerEvents.recommend,
        user,
        recommendations: sortedItems
    })
    
    debugger
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
